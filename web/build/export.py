import re
from tinygrad.codegen import to_program
from tinygrad.uop.ops import Ops, UOp
from tinygrad.engine.jit import TinyJit
from tinygrad.device import Device, Buffer
from tinygrad.helpers import Context, prod
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.nn.state import get_state_dict
C_TYPES = {dtypes.int: 'int', dtypes.float: 'float', dtypes.uchar: 'unsigned char', dtypes.char: 'signed char',
           dtypes.half: '__fp16', dtypes.uint: 'unsigned int'}


# built on tinygrad internals: keep tinygrad at commit 07821ca. Calls are walked in order (toposort merges identical calls)
def kernel_calls(linear):
    for s in linear.src:
        if s.op is Ops.CALL and s.body.op in (Ops.SINK, Ops.PROGRAM):
            yield s
        elif s.op in (Ops.CALL, Ops.CUSTOM_FUNCTION, Ops.LINEAR):
            yield from kernel_calls(s)


def compile_net(linear, output_bufs):
    output_name = {id(b): f'output{i}' for i, b in enumerate(output_bufs)}
    functions, bufs, calls, n_temp = {}, {}, [], 0

    def buf_name(bu):
        nonlocal n_temp
        if bu.op is Ops.PARAM:
            key, name, size = ('in', bu.arg.slot), f'input{bu.arg.slot}', prod(bu.shape) * bu.dtype.itemsize
        else:
            b = bu.buffer
            key, size = (id(b.base), b.offset, b.nbytes, bu.dtype), b.nbytes
            if key in bufs:
                return bufs[key][0]
            if (name := output_name.get(id(b))) is None:
                name, n_temp = f'buf_{n_temp}', n_temp + 1
        bufs[key] = (name, size, bu.dtype)
        return name

    for call in kernel_calls(linear):
        arg_uops = [b for b in call.src[1:] if not b.is_bound_var]
        prg = to_program(call.src[0], Device[arg_uops[0].device].renderer)
        fname, code = prg.src[0].arg.function_name, prg.src[2].arg
        version = 0
        while (fn := fname + (f'_v{version}' if version else '')) in functions and functions[fn] != code:
            version += 1
        functions[fn] = code
        args = []
        for p in prg.kernel_params:
            assert p.addrspace is not AddrSpace.ALU, 'symbolic variables are not supported'
            args.append(buf_name(call.src[1 + p.arg.slot]))
        calls.append((fn, args, prg.arg.global_size, prg.arg.local_size))
    return functions, calls, {name: (size, dtype, key) for key, (name, size, dtype) in bufs.items()}


def capture(model, *args):
    @TinyJit
    def run(*x):
        return [model(*x).realize()]

    for _ in range(2):
        out = run(*args)
    return run.captured._linears[()][0], [o.uop.base.realized for o in out]


# keeps the mask net at ~230 MiB of intermediates, largest buffer 64 MiB (WebGPU's default binding limit is 128 MiB)
def reuse_buffers(calls, bufs, weight_keys):
    temps = {n for n, (_, _, key) in bufs.items() if n.startswith('buf_') and key not in weight_keys}
    first_use, last_use = {}, {}
    for i, (_, args, _, _) in enumerate(calls):
        for b in args:
            if b in temps:
                first_use.setdefault(b, i)
                last_use[b] = i
    slot_sizes, free, slot = [], [], {}
    for i, (_, args, _, _) in enumerate(calls):
        for b in dict.fromkeys(args):
            if b in temps and first_use[b] == i:
                fits = [p for p in free if slot_sizes[p] >= bufs[b][0]]
                if fits:
                    p = min(fits, key=lambda p: slot_sizes[p])
                    free.remove(p)
                else:
                    slot_sizes.append(bufs[b][0])
                    p = len(slot_sizes) - 1
                slot[b] = p
        free += [slot[b] for b in dict.fromkeys(args) if b in temps and last_use[b] == i]

    def rename(n):
        return f'pbuf_{slot[n]}' if n in temps else n

    new_bufs = {n: v for n, v in bufs.items() if n not in temps}
    new_bufs |= {f'pbuf_{p}': (size, dtypes.float, None) for p, size in enumerate(slot_sizes)}
    return [(k, [rename(a) for a in args], grid, local) for k, args, grid, local in calls], new_bufs


def render_c(functions, calls, bufs, weight_names, n_in, n_out):
    def rename(key, code):
        m = re.search(r'void (\w+)\(unsigned char\*', code)
        return code if m is None or m.group(1) == key else code.replace(f'void {m.group(1)}(', f'void {key}(', 1)

    io = [f'output{i}' for i in range(n_out)] + [f'input{i}' for i in range(n_in)]
    weights = {n: v for n, v in bufs.items() if v[2] in weight_names}
    weight_idx = {n: i for i, n in enumerate(weights)}
    set_buf = 'void set_buf(size_t index, void* ptr) {\n  bufs[index] = ptr;\n}'
    lines = [rename(k, v) for k, v in functions.items()] + [f'void* bufs[{len(weight_idx)}];', set_buf]
    lines += [f'{C_TYPES[dt]} {n}[{size // dt.itemsize}];' for n, (size, dt, _) in bufs.items()
              if n not in weights and n not in io]

    def arg(a):
        return f'({C_TYPES[bufs[a][1]]} *)bufs[{weight_idx[a]}]' if a in weight_idx else a

    def call(name, args):
        fields = ' '.join(f'void* a{i};' for i in range(len(args)))
        return f'{name}((unsigned char*)&(struct {{ {fields} }}){{{", ".join(map(arg, args))}}});'

    lines += ['void net(' + ','.join(f'{C_TYPES[bufs[n][1]]}* {n}' for n in io) + ')', '{']
    lines += ['  ' + call(k, args) for k, args, _, _ in calls] + ['}']
    code = '\n'.join(['#include <tgmath.h>', '#include <stddef.h>'] + lines)
    return code, [weight_names[v[2]] for v in weights.values()]


JS_TEMPLATE = '''const {name} = (() => {{
const createEmptyBuf = (device, size) => device.createBuffer({{size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }});
const createInfinityUniformBuf = (device) => {{
  const buf = device.createBuffer({{ mappedAtCreation: true, size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }});
  new Float32Array(buf.getMappedRange())[0] = Infinity;
  buf.unmap();
  return buf;
}};
const createWeightBuf = (device, size, data) => {{
  const buf = device.createBuffer({{ size, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true }});
  new Uint8Array(buf.getMappedRange()).set(data); buf.unmap();
  return buf;
}};
const addComputePass = (device, commandEncoder, pipeline, layout, infinityUniformBuf, bufs, workgroup) => {{
  const bindGroup = device.createBindGroup({{
    layout: layout,
    entries: [{{ binding: 0, resource: {{ buffer: infinityUniformBuf }} }}, ...bufs.map((buffer, index) => ({{ binding: index + 1, resource: {{ buffer }} }}))]
  }});
  const passEncoder = commandEncoder.beginComputePass();
  passEncoder.setPipeline(pipeline);
  passEncoder.setBindGroup(0, bindGroup);
  passEncoder.dispatchWorkgroups(...workgroup);
  passEncoder.end();
}};

{kernel_code}

const load = async (device, weight) => {{
  const infinityBuf = createInfinityUniformBuf(device);
  const layouts = [{layouts}];
  {bufs}
  {io_bufs}
  const kernels = [{kernel_names}];
  const pipelines = await Promise.all(kernels.map((code, i) => device.createComputePipelineAsync({{
    layout: device.createPipelineLayout({{ bindGroupLayouts: [layouts[i]] }}),
    compute: {{ module: device.createShaderModule({{ code }}), entryPoint: "main" }},
  }})));
  return async ({params}) => {{
    const commandEncoder = device.createCommandEncoder();
    {writers}
    {passes}
    {copies}
    device.queue.submit([commandEncoder.finish()]);
    {readers}
    return [{results}];
  }};
}};
return {{ load }};
}})();
export default {name};
'''


def render_webgpu(functions, calls, bufs, weight_names, n_in, n_out, name):
    ins, outs = [f'input{i}' for i in range(n_in)], [f'output{i}' for i in range(n_out)]

    def entry(binding, kind):
        return f"{{ binding: {binding}, visibility: GPUShaderStage.COMPUTE, buffer: {{ type: '{kind}' }} }}"

    def storage(args):
        return ','.join(entry(i + 1, 'storage') for i in range(len(args)))

    def weight_buf(size, key):
        if key in weight_names:
            return f"createWeightBuf(device, {size}, weight('{weight_names[key]}'))"
        return f'createEmptyBuf(device, {size})'

    layouts = ','.join(f"device.createBindGroupLayout({{entries: [{entry(0, 'uniform')}, {storage(args)}]}})"
                       for _, args, _, _ in calls)
    nl = '\n    '
    wr, rd = 'GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE', 'GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ'
    return JS_TEMPLATE.format(
        name=name, layouts=layouts, kernel_names=', '.join(k for k, *_ in calls),
        kernel_code='\n\n'.join(f"const {k} = `{re.sub(r'fn \w+\(@builtin', 'fn main(@builtin', code)}`;"
                                for k, code in functions.items()),
        bufs=nl.join(f'const {n} = {weight_buf(size, key)};' for n, (size, _, key) in bufs.items()),
        io_bufs=nl.join([f'const gpuWriteBuffer{i} = device.createBuffer({{size:{n}.size, usage: {wr} }});'
                         for i, n in enumerate(ins)] +
                        [f'const gpuReadBuffer{i} = device.createBuffer({{size:{n}.size, usage: {rd} }});'
                         for i, n in enumerate(outs)]),
        params=','.join(f'_{n}' for n in ins),
        writers=nl.join(f'await gpuWriteBuffer{i}.mapAsync(GPUMapMode.WRITE);\n'
                        f'    new Float32Array(gpuWriteBuffer{i}.getMappedRange()).set(_{n});\n'
                        f'    gpuWriteBuffer{i}.unmap();\n'
                        f'    commandEncoder.copyBufferToBuffer(gpuWriteBuffer{i}, 0, {n}, 0, gpuWriteBuffer{i}.size);'
                        for i, n in enumerate(ins)),
        passes=nl.join(f'addComputePass(device, commandEncoder, pipelines[{i}], layouts[{i}], infinityBuf, '
                       f'[{", ".join(args)}], [{", ".join(map(str, g))}]);' for i, (_, args, g, _) in enumerate(calls)),
        copies=nl.join(f'commandEncoder.copyBufferToBuffer({n}, 0, gpuReadBuffer{i}, 0, {n}.size);'
                       for i, n in enumerate(outs)),
        readers=nl.join(f'await gpuReadBuffer{i}.mapAsync(GPUMapMode.READ);\n'
                        f'    const resultBuffer{i} = new Float32Array(gpuReadBuffer{i}.size/4);\n'
                        f'    resultBuffer{i}.set(new Float32Array(gpuReadBuffer{i}.getMappedRange()));\n'
                        f'    gpuReadBuffer{i}.unmap();' for i in range(n_out)),
        results=','.join(f'resultBuffer{i}' for i in range(n_out)))


# unlike tinygrad's export_model: weights are realized first, same-named kernels with different code get _vN, entry fn main
def export_model(model, target, *inputs, name='model'):
    dev = 'WEBGPU' if target == 'webgpu' else 'CPU'
    assert Device.DEFAULT == dev, f'export for {target} needs DEV={dev}'
    with Context(JIT=2):
        linear, output_bufs = capture(model, *inputs)
    functions, calls, bufs = compile_net(linear, output_bufs)
    state = get_state_dict(model)
    weight_names = {(id(b), b.offset, b.nbytes, x.dtype): key for key, x in state.items()
                    if (b := x.uop.base.realized) is not None}
    if target == 'wasm':
        return render_c(functions, calls, bufs, weight_names, len(inputs), len(output_bufs))
    calls, bufs = reuse_buffers(calls, bufs, weight_names)
    return render_webgpu(functions, calls, bufs, weight_names, len(inputs), len(output_bufs), name), state
