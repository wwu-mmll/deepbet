import re
DECL = re.compile(r'^\s+(float[24]?|int|unsigned long) \w+(\[\d+\])?( = .*)?;$')
FOR = re.compile(r'^( +)for \(int (\w+) = 0; \2 < (\d+); \2\+\+\) \{$')
RUNTIME = '''static float *g_output0, *g_input0, *g_input1;
void set_io(float* o, float* a, float* b) {{ g_output0 = o; g_input0 = a; g_input1 = b; }}
static void step(int i, int tid, int nt) {{
  switch (i) {{
{cases}
  }}
}}
static int bar_cnt, bar_gen;
static void barrier(int nt) {{
  int gen = __atomic_load_n(&bar_gen, __ATOMIC_SEQ_CST);
  if (__atomic_add_fetch(&bar_cnt, 1, __ATOMIC_SEQ_CST) == nt) {{
    __atomic_store_n(&bar_cnt, 0, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&bar_gen, 1, __ATOMIC_SEQ_CST);
    __builtin_wasm_memory_atomic_notify(&bar_gen, 0x7fffffff);
  }} else {{
    for (int s = 0; s < 4000 && __atomic_load_n(&bar_gen, __ATOMIC_SEQ_CST) == gen; s++);
    while (__atomic_load_n(&bar_gen, __ATOMIC_SEQ_CST) == gen) __builtin_wasm_memory_atomic_wait32(&bar_gen, gen, -1);
  }}
}}
void run_all(int tid, int nt) {{
  for (int i = 0; i < {n_calls}; i++) {{ step(i, tid, nt); if (nt > 1) barrier(nt); }}
}}
'''


def parallel_loops(body):
    stores = [i for i, line in enumerate(body) if re.match(r'^\s*\*', line)]
    first = next((i for i, line in enumerate(body) if FOR.match(line)), None)
    if first is None or any(s < first for s in stores):
        return []
    loops, i = [], first
    while True:
        m = FOR.match(body[i])
        indent = len(m[1])
        end = next(j for j in range(i + 1, len(body)) if body[j] == ' ' * indent + '}')
        if all(i < s < end for s in stores):
            loops.append((i, indent, m[2], int(m[3]), end))
        j = i + 1
        while DECL.match(body[j]) and len(body[j]) - len(body[j].lstrip()) == indent + 2:
            j += 1
        inner = FOR.match(body[j])
        if not (inner and len(inner[1]) == indent + 2):
            break
        i = j
    return loops


# each kernel runs a slice of one output loop per thread, barrier after each kernel; masks match the single-thread build
def make_threaded(code):
    def kernel(m):
        name, arg, body = m[1], m[2], m[3].split('\n')
        loops = parallel_loops(body)
        if loops:
            big = [x for x in loops if x[3] >= 64]
            i, indent, var, trips, _ = big[0] if big else max(loops, key=lambda x: x[3])
            body[i] = f'{" " * indent}for (int {var} = ({trips}*tid)/nt; {var} < ({trips}*(tid+1))/nt; {var}++) {{'
            prefix = ''
        else:
            prefix = '  if (tid != 0) return;\n'
        return f'void {name}(unsigned char* restrict {arg}, int tid, int nt) {{\n{prefix}' + '\n'.join(body) + '}\n'

    code = re.sub(r'^void (\w+)\(unsigned char\* restrict (\w+)\) \{\n(.*?)^\}\n', kernel, code, flags=re.S | re.M)
    net = re.search(r'^void net\(float\* output0,float\* input0,float\* input1\)\n\{\n(.*?)^\}(?:\n|\Z)', code,
                    re.S | re.M)
    calls = [line.strip() for line in net[1].strip().split('\n')]
    cases = []
    for i, call in enumerate(calls):
        assert call.endswith('});'), call
        call = re.sub(r'\b(output0|input0|input1)\b', lambda m: 'g_' + m[1], call[:-2]) + ', tid, nt);'
        cases.append(f'    case {i}: {call} break;')
    runtime = RUNTIME.format(cases='\n'.join(cases), n_calls=len(calls))
    return (code[:net.start()] + '\n' + runtime + code[net.end():]).replace('#include <tgmath.h>', '')


def memory_limits(wasm):
    def leb128(pos):
        value = shift = 0
        while True:
            byte = wasm[pos]
            pos += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value, pos

    pos = 8
    while pos < len(wasm):
        section_id = wasm[pos]
        size, pos = leb128(pos + 1)
        end = pos + size
        if section_id == 2:
            count, q = leb128(pos)
            for _ in range(count):
                length, q = leb128(q)
                q += length
                length, q = leb128(q)
                q += length
                kind = wasm[q]
                q += 1
                assert kind == 2, f'unexpected import kind {kind}'
                flags = wasm[q]
                initial, q = leb128(q + 1)
                maximum = leb128(q)[0] if flags & 1 else None
                return initial, maximum
        pos = end
    raise AssertionError('no memory import')
