const mask = (() => {
const createEmptyBuf = (device, size) => device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
const createInfinityUniformBuf = (device) => {
  const buf = device.createBuffer({ mappedAtCreation: true, size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  new Float32Array(buf.getMappedRange())[0] = Infinity;
  buf.unmap();
  return buf;
};
const createWeightBuf = (device, size, data) => {
  const buf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Uint8Array(buf.getMappedRange()).set(data); buf.unmap();
  return buf;
};
const addComputePass = (device, commandEncoder, pipeline, layout, infinityUniformBuf, bufs, workgroup) => {
  const bindGroup = device.createBindGroup({
    layout: layout,
    entries: [{ binding: 0, resource: { buffer: infinityUniformBuf } }, ...bufs.map((buffer, index) => ({ binding: index + 1, resource: { buffer } }))]
  });
  const passEncoder = commandEncoder.beginComputePass();
  passEncoder.setPipeline(pipeline);
  passEncoder.setBindGroup(0, bindGroup);
  passEncoder.dispatchWorkgroups(...workgroup);
  passEncoder.end();
};

const r_512_32_4_64_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_3:array<f32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,4>;
  var val0 = data2_3[0];
  var val1 = data2_3[1];
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx0 = i32(lindex.x); /* 32 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx0);
  var alu0 = (1/(val1-val0));
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var alu5 = (bitcast<i32>((cast0<<15u))+bitcast<i32>((cast1<<10u))+bitcast<i32>((bitcast<u32>(Lidx0)<<2u)));
    var val2 = data1_16777216[alu5];
    var val3 = data1_16777216[(alu5+1)];
    var val4 = data1_16777216[(alu5+2)];
    var val5 = data1_16777216[(alu5+256)];
    var val6 = data1_16777216[(alu5+257)];
    var val7 = data1_16777216[(alu5+258)];
    var val8 = data1_16777216[(alu5+259)];
    var val9 = data1_16777216[(alu5+3)];
    var val10 = data1_16777216[(alu5+512)];
    var val11 = data1_16777216[(alu5+513)];
    var val12 = data1_16777216[(alu5+514)];
    var val13 = data1_16777216[(alu5+515)];
    var val14 = data1_16777216[(alu5+768)];
    var val15 = data1_16777216[(alu5+769)];
    var val16 = data1_16777216[(alu5+770)];
    var val17 = data1_16777216[(alu5+771)];
    var alu6 = ((val2-val0)*alu0);
    var alu7 = ((val3-val0)*alu0);
    var alu8 = select(alu6,0.0f,(alu6<0.0f));
    var alu9 = select(alu7,0.0f,(alu7<0.0f));
    var alu10 = select(alu8,1.0f,(1.0f<alu8));
    var alu11 = select(alu9,1.0f,(1.0f<alu9));
    var alu12 = ((val4-val0)*alu0);
    var alu13 = select(alu12,0.0f,(alu12<0.0f));
    var alu14 = select(alu13,1.0f,(1.0f<alu13));
    var alu15 = ((val9-val0)*alu0);
    var alu16 = select(alu15,0.0f,(alu15<0.0f));
    var alu17 = select(alu16,1.0f,(1.0f<alu16));
    var alu18 = ((val5-val0)*alu0);
    var alu19 = ((val6-val0)*alu0);
    var alu20 = select(alu18,0.0f,(alu18<0.0f));
    var alu21 = select(alu19,0.0f,(alu19<0.0f));
    var alu22 = select(alu20,1.0f,(1.0f<alu20));
    var alu23 = select(alu21,1.0f,(1.0f<alu21));
    var alu24 = ((val7-val0)*alu0);
    var alu25 = select(alu24,0.0f,(alu24<0.0f));
    var alu26 = select(alu25,1.0f,(1.0f<alu25));
    var alu27 = ((val8-val0)*alu0);
    var alu28 = select(alu27,0.0f,(alu27<0.0f));
    var alu29 = select(alu28,1.0f,(1.0f<alu28));
    var alu30 = ((val10-val0)*alu0);
    var alu31 = ((val11-val0)*alu0);
    var alu32 = select(alu30,0.0f,(alu30<0.0f));
    var alu33 = select(alu31,0.0f,(alu31<0.0f));
    var alu34 = select(alu32,1.0f,(1.0f<alu32));
    var alu35 = select(alu33,1.0f,(1.0f<alu33));
    var alu36 = ((val12-val0)*alu0);
    var alu37 = select(alu36,0.0f,(alu36<0.0f));
    var alu38 = select(alu37,1.0f,(1.0f<alu37));
    var alu39 = ((val13-val0)*alu0);
    var alu40 = select(alu39,0.0f,(alu39<0.0f));
    var alu41 = select(alu40,1.0f,(1.0f<alu40));
    var alu42 = ((val14-val0)*alu0);
    var alu43 = ((val15-val0)*alu0);
    var alu44 = select(alu42,0.0f,(alu42<0.0f));
    var alu45 = select(alu43,0.0f,(alu43<0.0f));
    var alu46 = select(alu44,1.0f,(1.0f<alu44));
    var alu47 = select(alu45,1.0f,(1.0f<alu45));
    var alu48 = ((val16-val0)*alu0);
    var alu49 = select(alu48,0.0f,(alu48<0.0f));
    var alu50 = select(alu49,1.0f,(1.0f<alu49));
    var alu51 = ((val17-val0)*alu0);
    var alu52 = select(alu51,0.0f,(alu51<0.0f));
    var alu53 = select(alu52,1.0f,(1.0f<alu52));
    buf0[0] = (buf0[0]+alu10+alu11+alu14+alu17);
    buf0[1] = (buf0[1]+alu22+alu23+alu26+alu29);
    buf0[2] = (buf0[2]+alu34+alu35+alu38+alu41);
    buf0[3] = (buf0[3]+alu46+alu47+alu50+alu53);
  }
  var alu59 = (bitcast<i32>((cast0<<7u))+bitcast<i32>((cast1<<2u)));
  data0_65536[alu59] = buf0[0];
  data0_65536[(alu59+1)] = buf0[1];
  data0_65536[(alu59+2)] = buf0[2];
  data0_65536[(alu59+3)] = buf0[3];
}`;

const r_256_16_16 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_256:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 256 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var val0 = data1_65536[(bitcast<i32>((bitcast<u32>(lidx0)<<4u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<8u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_256[gidx0] = buf1[0];
  }
}`;

const r_16_16 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_256:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var val0 = data1_256[(bitcast<i32>((bitcast<u32>(lidx0)<<4u))+Lidx0)];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx101 = 0; Lidx101 < 16; Lidx101++) {
    var val1 = buf2[Lidx101];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_1[0] = (buf1[0]*5.960464477539063e-08f);
  }
}`;

const r_512_32_4_64_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_3:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_1:array<f32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,4>;
  var val0 = data2_3[0];
  var val1 = data2_3[1];
  var val2 = data3_1[0];
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx0 = i32(lindex.x); /* 32 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx0);
  var alu0 = (1/(val1-val0));
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var alu5 = (bitcast<i32>((cast0<<15u))+bitcast<i32>((cast1<<10u))+bitcast<i32>((bitcast<u32>(Lidx0)<<2u)));
    var val3 = data1_16777216[alu5];
    var val4 = data1_16777216[(alu5+1)];
    var val5 = data1_16777216[(alu5+2)];
    var val6 = data1_16777216[(alu5+256)];
    var val7 = data1_16777216[(alu5+257)];
    var val8 = data1_16777216[(alu5+258)];
    var val9 = data1_16777216[(alu5+259)];
    var val10 = data1_16777216[(alu5+3)];
    var val11 = data1_16777216[(alu5+512)];
    var val12 = data1_16777216[(alu5+513)];
    var val13 = data1_16777216[(alu5+514)];
    var val14 = data1_16777216[(alu5+515)];
    var val15 = data1_16777216[(alu5+768)];
    var val16 = data1_16777216[(alu5+769)];
    var val17 = data1_16777216[(alu5+770)];
    var val18 = data1_16777216[(alu5+771)];
    var alu6 = ((val3-val0)*alu0);
    var alu7 = ((val4-val0)*alu0);
    var alu8 = select(alu6,0.0f,(alu6<0.0f));
    var alu9 = select(alu8,1.0f,(1.0f<alu8));
    var alu10 = (alu9-val2);
    var alu11 = select(alu7,0.0f,(alu7<0.0f));
    var alu12 = select(alu11,1.0f,(1.0f<alu11));
    var alu13 = (alu12-val2);
    var alu14 = ((val5-val0)*alu0);
    var alu15 = select(alu14,0.0f,(alu14<0.0f));
    var alu16 = select(alu15,1.0f,(1.0f<alu15));
    var alu17 = (alu16-val2);
    var alu18 = ((val10-val0)*alu0);
    var alu19 = select(alu18,0.0f,(alu18<0.0f));
    var alu20 = select(alu19,1.0f,(1.0f<alu19));
    var alu21 = (alu20-val2);
    var alu22 = ((val6-val0)*alu0);
    var alu23 = ((val7-val0)*alu0);
    var alu24 = select(alu22,0.0f,(alu22<0.0f));
    var alu25 = select(alu24,1.0f,(1.0f<alu24));
    var alu26 = (alu25-val2);
    var alu27 = select(alu23,0.0f,(alu23<0.0f));
    var alu28 = select(alu27,1.0f,(1.0f<alu27));
    var alu29 = (alu28-val2);
    var alu30 = ((val8-val0)*alu0);
    var alu31 = select(alu30,0.0f,(alu30<0.0f));
    var alu32 = select(alu31,1.0f,(1.0f<alu31));
    var alu33 = (alu32-val2);
    var alu34 = ((val9-val0)*alu0);
    var alu35 = select(alu34,0.0f,(alu34<0.0f));
    var alu36 = select(alu35,1.0f,(1.0f<alu35));
    var alu37 = (alu36-val2);
    var alu38 = ((val11-val0)*alu0);
    var alu39 = ((val12-val0)*alu0);
    var alu40 = select(alu38,0.0f,(alu38<0.0f));
    var alu41 = select(alu40,1.0f,(1.0f<alu40));
    var alu42 = (alu41-val2);
    var alu43 = select(alu39,0.0f,(alu39<0.0f));
    var alu44 = select(alu43,1.0f,(1.0f<alu43));
    var alu45 = (alu44-val2);
    var alu46 = ((val13-val0)*alu0);
    var alu47 = select(alu46,0.0f,(alu46<0.0f));
    var alu48 = select(alu47,1.0f,(1.0f<alu47));
    var alu49 = (alu48-val2);
    var alu50 = ((val14-val0)*alu0);
    var alu51 = select(alu50,0.0f,(alu50<0.0f));
    var alu52 = select(alu51,1.0f,(1.0f<alu51));
    var alu53 = (alu52-val2);
    var alu54 = ((val15-val0)*alu0);
    var alu55 = ((val16-val0)*alu0);
    var alu56 = select(alu54,0.0f,(alu54<0.0f));
    var alu57 = select(alu56,1.0f,(1.0f<alu56));
    var alu58 = (alu57-val2);
    var alu59 = select(alu55,0.0f,(alu55<0.0f));
    var alu60 = select(alu59,1.0f,(1.0f<alu59));
    var alu61 = (alu60-val2);
    var alu62 = ((val17-val0)*alu0);
    var alu63 = select(alu62,0.0f,(alu62<0.0f));
    var alu64 = select(alu63,1.0f,(1.0f<alu63));
    var alu65 = (alu64-val2);
    var alu66 = ((val18-val0)*alu0);
    var alu67 = select(alu66,0.0f,(alu66<0.0f));
    var alu68 = select(alu67,1.0f,(1.0f<alu67));
    var alu69 = (alu68-val2);
    buf0[0] = (buf0[0]+(alu10*alu10)+(alu13*alu13)+(alu17*alu17)+(alu21*alu21));
    buf0[1] = (buf0[1]+(alu26*alu26)+(alu29*alu29)+(alu33*alu33)+(alu37*alu37));
    buf0[2] = (buf0[2]+(alu42*alu42)+(alu45*alu45)+(alu49*alu49)+(alu53*alu53));
    buf0[3] = (buf0[3]+(alu58*alu58)+(alu61*alu61)+(alu65*alu65)+(alu69*alu69));
  }
  var alu75 = (bitcast<i32>((cast0<<7u))+bitcast<i32>((cast1<<2u)));
  data0_65536[alu75] = buf0[0];
  data0_65536[(alu75+1)] = buf0[1];
  data0_65536[(alu75+2)] = buf0[2];
  data0_65536[(alu75+3)] = buf0[3];
}`;

const r_131072_32_4_256_64_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_3:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_256:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_256:array<f32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data3_256[Lidx0];
    buf0[0] = (buf0[0]+val0);
  }
  buf1[0] = 0.0f;
  for (var Lidx1 = 0; Lidx1 < 64; Lidx1++) {
    var cast0 = bitcast<i32>((bitcast<u32>(Lidx1)<<2u));
    var val1 = data4_256[cast0];
    var val2 = data4_256[(cast0+1)];
    var val3 = data4_256[(cast0+2)];
    var val4 = data4_256[(cast0+3)];
    buf1[0] = (buf1[0]+val1+val2+val3+val4);
  }
  var gidx0 = i32(gindex.x); /* 32768 */
  var gidx1 = i32(gindex.y); /* 4 */
  var lidx0 = i32(lindex.x); /* 32 */
  var alu6 = (bitcast<i32>((bitcast<u32>(gidx0)<<9u))+bitcast<i32>((bitcast<u32>(gidx1)<<7u))+bitcast<i32>((bitcast<u32>(lidx0)<<2u)));
  var val5 = data1_16777216[alu6];
  var alu7 = (alu6+1);
  var val6 = data1_16777216[alu7];
  var alu8 = (alu6+2);
  var val7 = data1_16777216[alu8];
  var alu9 = (alu6+3);
  var val8 = data1_16777216[alu9];
  var val9 = data2_3[0];
  var val10 = data2_3[1];
  var alu10 = (1/sqrt((buf1[0]*5.960465188081798e-08f)));
  var alu11 = (1/(val10-val9));
  var alu12 = (buf0[0]*-5.960464477539063e-08f);
  var alu13 = ((val5-val9)*alu11);
  var alu14 = select(alu13,0.0f,(alu13<0.0f));
  var alu15 = select(alu14,1.0f,(1.0f<alu14));
  var alu16 = ((val6-val9)*alu11);
  var alu17 = select(alu16,0.0f,(alu16<0.0f));
  var alu18 = select(alu17,1.0f,(1.0f<alu17));
  var alu19 = ((val7-val9)*alu11);
  var alu20 = select(alu19,0.0f,(alu19<0.0f));
  var alu21 = select(alu20,1.0f,(1.0f<alu20));
  var alu22 = ((val8-val9)*alu11);
  var alu23 = select(alu22,0.0f,(alu22<0.0f));
  var alu24 = select(alu23,1.0f,(1.0f<alu23));
  data0_16777216[alu6] = ((0.22599999606609344f*(alu15+alu12)*alu10)+0.4490000009536743f);
  data0_16777216[alu7] = ((0.22599999606609344f*(alu18+alu12)*alu10)+0.4490000009536743f);
  data0_16777216[alu8] = ((0.22599999606609344f*(alu21+alu12)*alu10)+0.4490000009536743f);
  data0_16777216[alu9] = ((0.22599999606609344f*(alu24+alu12)*alu10)+0.4490000009536743f);
}`;

const r_2_128_16_2_8_16_4_4_7_7_7 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_5488:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var gidx1 = i32(gindex.y); /* 128 */
  var gidx2 = i32(gindex.z); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var cast1 = bitcast<u32>(lidx0);
  var cast2 = bitcast<u32>(lidx1);
  var alu0 = (gidx0>>4u);
  var cast3 = bitcast<u32>(alu0);
  var alu1 = (gidx0&15);
  var cast4 = bitcast<u32>(alu1);
  var alu2 = (bitcast<i32>((cast3<<4u))+lidx1);
  var alu3 = (bitcast<i32>((cast3<<7u))+bitcast<i32>((cast2<<3u)));
  var alu4 = ((((lidx1+15)>>4u)+alu0+1)>>1u);
  var alu5 = ((((lidx1+1)>>4u)+alu0)>>1u);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 7; Lidx0++) {
    var alu22 = (bitcast<i32>((cast0<<1u))+Lidx0);
    var alu23 = ((2<alu22)&(alu22<259));
    for (var Lidx1 = 0; Lidx1 < 7; Lidx1++) {
      var alu24 = (bitcast<i32>((cast4<<4u))+bitcast<i32>((cast1<<1u))+Lidx1);
      var alu25 = (alu3+bitcast<i32>((bitcast<u32>(((alu24+alu4+252)&255))<<8u))+bitcast<i32>((bitcast<u32>(((alu22+((((((alu4+Lidx1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu26 = ((2<alu24)&(alu24<259));
      var alu27 = ((0<alu2)&alu26&alu23);
      var val0 = select(0.0f, data1_16777216[(alu25+i32(-1))], alu27);
      var val1 = select(0.0f, data1_16777216[(alu25+i32(-2))], alu27);
      var val2 = select(0.0f, data1_16777216[(alu25+i32(-3))], alu27);
      var alu28 = (alu3+bitcast<i32>((bitcast<u32>(((alu24+alu5+253)&255))<<8u))+bitcast<i32>((bitcast<u32>(((alu22+((((((alu5+Lidx1+1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu29 = ((alu2<31)&alu26&alu23);
      var val3 = select(0.0f, data1_16777216[(alu28+8)], alu29);
      var val4 = select(0.0f, data1_16777216[(alu28+9)], alu29);
      var alu30 = (bitcast<i32>((cast4<<12u))+bitcast<i32>((cast1<<9u))+bitcast<i32>((bitcast<u32>(Lidx1)<<8u))+alu3+bitcast<i32>((bitcast<u32>(((alu22+((((((Lidx1+1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu31 = (alu26&alu23);
      var val5 = select(0.0f, data1_16777216[(alu30+i32(-761))], alu31);
      var val6 = select(0.0f, data1_16777216[(alu30+i32(-762))], alu31);
      var val7 = select(0.0f, data1_16777216[(alu30+i32(-763))], alu31);
      var val8 = select(0.0f, data1_16777216[(alu30+i32(-764))], alu31);
      var val9 = select(0.0f, data1_16777216[(alu30+i32(-765))], alu31);
      var val10 = select(0.0f, data1_16777216[(alu30+i32(-766))], alu31);
      var val11 = select(0.0f, data1_16777216[(alu30+i32(-767))], alu31);
      var val12 = select(0.0f, data1_16777216[(alu30+i32(-768))], alu31);
      var alu32 = ((Lidx0*49)+(Lidx1*7)+(gidx2*1372));
      var val13 = data2_5488[(alu32+1)];
      var val14 = data2_5488[(alu32+1029)];
      var val15 = data2_5488[(alu32+1030)];
      var val16 = data2_5488[(alu32+1031)];
      var val17 = data2_5488[(alu32+1032)];
      var val18 = data2_5488[(alu32+1033)];
      var val19 = data2_5488[(alu32+1034)];
      var val20 = data2_5488[(alu32+1035)];
      var val21 = data2_5488[(alu32+2)];
      var val22 = data2_5488[(alu32+3)];
      var val23 = data2_5488[(alu32+343)];
      var val24 = data2_5488[(alu32+344)];
      var val25 = data2_5488[(alu32+345)];
      var val26 = data2_5488[(alu32+346)];
      var val27 = data2_5488[(alu32+347)];
      var val28 = data2_5488[(alu32+348)];
      var val29 = data2_5488[(alu32+349)];
      var val30 = data2_5488[(alu32+4)];
      var val31 = data2_5488[(alu32+5)];
      var val32 = data2_5488[(alu32+6)];
      var val33 = data2_5488[(alu32+686)];
      var val34 = data2_5488[(alu32+687)];
      var val35 = data2_5488[(alu32+688)];
      var val36 = data2_5488[(alu32+689)];
      var val37 = data2_5488[(alu32+690)];
      var val38 = data2_5488[(alu32+691)];
      var val39 = data2_5488[(alu32+692)];
      var val40 = data2_5488[alu32];
      buf0[0] = (buf0[0]+(val2*val40)+(val1*val13)+(val0*val21)+(val12*val22)+(val11*val30)+(val10*val31)+(val9*val32));
      buf0[1] = (buf0[1]+(val2*val23)+(val1*val24)+(val0*val25)+(val12*val26)+(val11*val27)+(val10*val28)+(val9*val29));
      buf0[10] = (buf0[10]+(val11*val33)+(val10*val34)+(val9*val35)+(val8*val36)+(val7*val37)+(val6*val38)+(val5*val39));
      buf0[11] = (buf0[11]+(val11*val14)+(val10*val15)+(val9*val16)+(val8*val17)+(val7*val18)+(val6*val19)+(val5*val20));
      buf0[12] = (buf0[12]+(val9*val40)+(val8*val13)+(val7*val21)+(val6*val22)+(val5*val30)+(val3*val31)+(val4*val32));
      buf0[13] = (buf0[13]+(val9*val23)+(val8*val24)+(val7*val25)+(val6*val26)+(val5*val27)+(val3*val28)+(val4*val29));
      buf0[14] = (buf0[14]+(val9*val33)+(val8*val34)+(val7*val35)+(val6*val36)+(val5*val37)+(val3*val38)+(val4*val39));
      buf0[15] = (buf0[15]+(val9*val14)+(val8*val15)+(val7*val16)+(val6*val17)+(val5*val18)+(val3*val19)+(val4*val20));
      buf0[2] = (buf0[2]+(val2*val33)+(val1*val34)+(val0*val35)+(val12*val36)+(val11*val37)+(val10*val38)+(val9*val39));
      buf0[3] = (buf0[3]+(val2*val14)+(val1*val15)+(val0*val16)+(val12*val17)+(val11*val18)+(val10*val19)+(val9*val20));
      buf0[4] = (buf0[4]+(val0*val40)+(val12*val13)+(val11*val21)+(val10*val22)+(val9*val30)+(val8*val31)+(val7*val32));
      buf0[5] = (buf0[5]+(val0*val23)+(val12*val24)+(val11*val25)+(val10*val26)+(val9*val27)+(val8*val28)+(val7*val29));
      buf0[6] = (buf0[6]+(val0*val33)+(val12*val34)+(val11*val35)+(val10*val36)+(val9*val37)+(val8*val38)+(val7*val39));
      buf0[7] = (buf0[7]+(val0*val14)+(val12*val15)+(val11*val16)+(val10*val17)+(val9*val18)+(val8*val19)+(val7*val20));
      buf0[8] = (buf0[8]+(val11*val40)+(val10*val13)+(val9*val21)+(val8*val22)+(val7*val30)+(val6*val31)+(val5*val32));
      buf0[9] = (buf0[9]+(val11*val23)+(val10*val24)+(val9*val25)+(val8*val26)+(val7*val27)+(val6*val28)+(val5*val29));
    }
  }
  var alu51 = (bitcast<i32>((cast3<<6u))+bitcast<i32>((cast2<<2u))+(bitcast<i32>((cast4<<10u))+bitcast<i32>((cast1<<7u)))+bitcast<i32>((cast0<<14u))+bitcast<i32>((bitcast<u32>(gidx2)<<23u)));
  data0_16777216[alu51] = buf0[0];
  data0_16777216[(alu51+1)] = buf0[4];
  data0_16777216[(alu51+2)] = buf0[8];
  data0_16777216[(alu51+2097152)] = buf0[1];
  data0_16777216[(alu51+2097153)] = buf0[5];
  data0_16777216[(alu51+2097154)] = buf0[9];
  data0_16777216[(alu51+2097155)] = buf0[13];
  data0_16777216[(alu51+3)] = buf0[12];
  data0_16777216[(alu51+4194304)] = buf0[2];
  data0_16777216[(alu51+4194305)] = buf0[6];
  data0_16777216[(alu51+4194306)] = buf0[10];
  data0_16777216[(alu51+4194307)] = buf0[14];
  data0_16777216[(alu51+6291456)] = buf0[3];
  data0_16777216[(alu51+6291457)] = buf0[7];
  data0_16777216[(alu51+6291458)] = buf0[11];
  data0_16777216[(alu51+6291459)] = buf0[15];
}`;

const r_2_128_16_2_8_16_4_4_7_7_7_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_5488:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var gidx1 = i32(gindex.y); /* 128 */
  var gidx2 = i32(gindex.z); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var cast1 = bitcast<u32>(lidx0);
  var cast2 = bitcast<u32>(lidx1);
  var alu0 = (gidx0>>4u);
  var cast3 = bitcast<u32>(alu0);
  var alu1 = (gidx0&15);
  var cast4 = bitcast<u32>(alu1);
  var alu2 = (bitcast<i32>((cast3<<4u))+lidx1);
  var alu3 = (bitcast<i32>((cast3<<7u))+bitcast<i32>((cast2<<3u)));
  var alu4 = ((((lidx1+15)>>4u)+alu0+1)>>1u);
  var alu5 = ((((lidx1+1)>>4u)+alu0)>>1u);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 7; Lidx0++) {
    var alu22 = (bitcast<i32>((cast0<<1u))+Lidx0);
    var alu23 = ((2<alu22)&(alu22<259));
    for (var Lidx1 = 0; Lidx1 < 7; Lidx1++) {
      var alu24 = (bitcast<i32>((cast4<<4u))+bitcast<i32>((cast1<<1u))+Lidx1);
      var alu25 = (alu3+bitcast<i32>((bitcast<u32>(((alu24+alu4+252)&255))<<8u))+bitcast<i32>((bitcast<u32>(((alu22+((((((alu4+Lidx1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu26 = ((2<alu24)&(alu24<259));
      var alu27 = ((0<alu2)&alu26&alu23);
      var val0 = select(0.0f, data1_16777216[(alu25+i32(-1))], alu27);
      var val1 = select(0.0f, data1_16777216[(alu25+i32(-2))], alu27);
      var val2 = select(0.0f, data1_16777216[(alu25+i32(-3))], alu27);
      var alu28 = (alu3+bitcast<i32>((bitcast<u32>(((alu24+alu5+253)&255))<<8u))+bitcast<i32>((bitcast<u32>(((alu22+((((((alu5+Lidx1+1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu29 = ((alu2<31)&alu26&alu23);
      var val3 = select(0.0f, data1_16777216[(alu28+8)], alu29);
      var val4 = select(0.0f, data1_16777216[(alu28+9)], alu29);
      var alu30 = (bitcast<i32>((cast4<<12u))+bitcast<i32>((cast1<<9u))+bitcast<i32>((bitcast<u32>(Lidx1)<<8u))+alu3+bitcast<i32>((bitcast<u32>(((alu22+((((((Lidx1+1)>>1u)+lidx0+6)>>3u)+alu1+15)>>4u)+252)&255))<<16u)));
      var alu31 = (alu26&alu23);
      var val5 = select(0.0f, data1_16777216[(alu30+i32(-761))], alu31);
      var val6 = select(0.0f, data1_16777216[(alu30+i32(-762))], alu31);
      var val7 = select(0.0f, data1_16777216[(alu30+i32(-763))], alu31);
      var val8 = select(0.0f, data1_16777216[(alu30+i32(-764))], alu31);
      var val9 = select(0.0f, data1_16777216[(alu30+i32(-765))], alu31);
      var val10 = select(0.0f, data1_16777216[(alu30+i32(-766))], alu31);
      var val11 = select(0.0f, data1_16777216[(alu30+i32(-767))], alu31);
      var val12 = select(0.0f, data1_16777216[(alu30+i32(-768))], alu31);
      var alu32 = ((Lidx0*49)+(Lidx1*7)+(gidx2*1372));
      var val13 = data2_5488[(alu32+2744)];
      var val14 = data2_5488[(alu32+2745)];
      var val15 = data2_5488[(alu32+2746)];
      var val16 = data2_5488[(alu32+2747)];
      var val17 = data2_5488[(alu32+2748)];
      var val18 = data2_5488[(alu32+2749)];
      var val19 = data2_5488[(alu32+2750)];
      var val20 = data2_5488[(alu32+3087)];
      var val21 = data2_5488[(alu32+3088)];
      var val22 = data2_5488[(alu32+3089)];
      var val23 = data2_5488[(alu32+3090)];
      var val24 = data2_5488[(alu32+3091)];
      var val25 = data2_5488[(alu32+3092)];
      var val26 = data2_5488[(alu32+3093)];
      var val27 = data2_5488[(alu32+3430)];
      var val28 = data2_5488[(alu32+3431)];
      var val29 = data2_5488[(alu32+3432)];
      var val30 = data2_5488[(alu32+3433)];
      var val31 = data2_5488[(alu32+3434)];
      var val32 = data2_5488[(alu32+3435)];
      var val33 = data2_5488[(alu32+3436)];
      var val34 = data2_5488[(alu32+3773)];
      var val35 = data2_5488[(alu32+3774)];
      var val36 = data2_5488[(alu32+3775)];
      var val37 = data2_5488[(alu32+3776)];
      var val38 = data2_5488[(alu32+3777)];
      var val39 = data2_5488[(alu32+3778)];
      var val40 = data2_5488[(alu32+3779)];
      buf0[0] = (buf0[0]+(val2*val13)+(val1*val14)+(val0*val15)+(val12*val16)+(val11*val17)+(val10*val18)+(val9*val19));
      buf0[1] = (buf0[1]+(val2*val20)+(val1*val21)+(val0*val22)+(val12*val23)+(val11*val24)+(val10*val25)+(val9*val26));
      buf0[10] = (buf0[10]+(val11*val27)+(val10*val28)+(val9*val29)+(val8*val30)+(val7*val31)+(val6*val32)+(val5*val33));
      buf0[11] = (buf0[11]+(val11*val34)+(val10*val35)+(val9*val36)+(val8*val37)+(val7*val38)+(val6*val39)+(val5*val40));
      buf0[12] = (buf0[12]+(val9*val13)+(val8*val14)+(val7*val15)+(val6*val16)+(val5*val17)+(val3*val18)+(val4*val19));
      buf0[13] = (buf0[13]+(val9*val20)+(val8*val21)+(val7*val22)+(val6*val23)+(val5*val24)+(val3*val25)+(val4*val26));
      buf0[14] = (buf0[14]+(val9*val27)+(val8*val28)+(val7*val29)+(val6*val30)+(val5*val31)+(val3*val32)+(val4*val33));
      buf0[15] = (buf0[15]+(val9*val34)+(val8*val35)+(val7*val36)+(val6*val37)+(val5*val38)+(val3*val39)+(val4*val40));
      buf0[2] = (buf0[2]+(val2*val27)+(val1*val28)+(val0*val29)+(val12*val30)+(val11*val31)+(val10*val32)+(val9*val33));
      buf0[3] = (buf0[3]+(val2*val34)+(val1*val35)+(val0*val36)+(val12*val37)+(val11*val38)+(val10*val39)+(val9*val40));
      buf0[4] = (buf0[4]+(val0*val13)+(val12*val14)+(val11*val15)+(val10*val16)+(val9*val17)+(val8*val18)+(val7*val19));
      buf0[5] = (buf0[5]+(val0*val20)+(val12*val21)+(val11*val22)+(val10*val23)+(val9*val24)+(val8*val25)+(val7*val26));
      buf0[6] = (buf0[6]+(val0*val27)+(val12*val28)+(val11*val29)+(val10*val30)+(val9*val31)+(val8*val32)+(val7*val33));
      buf0[7] = (buf0[7]+(val0*val34)+(val12*val35)+(val11*val36)+(val10*val37)+(val9*val38)+(val8*val39)+(val7*val40));
      buf0[8] = (buf0[8]+(val11*val13)+(val10*val14)+(val9*val15)+(val8*val16)+(val7*val17)+(val6*val18)+(val5*val19));
      buf0[9] = (buf0[9]+(val11*val20)+(val10*val21)+(val9*val22)+(val8*val23)+(val7*val24)+(val6*val25)+(val5*val26));
    }
  }
  var alu51 = (bitcast<i32>((cast3<<6u))+bitcast<i32>((cast2<<2u))+(bitcast<i32>((cast4<<10u))+bitcast<i32>((cast1<<7u)))+bitcast<i32>((cast0<<14u))+bitcast<i32>((bitcast<u32>(gidx2)<<23u)));
  data0_16777216[alu51] = buf0[0];
  data0_16777216[(alu51+1)] = buf0[4];
  data0_16777216[(alu51+2)] = buf0[8];
  data0_16777216[(alu51+2097152)] = buf0[1];
  data0_16777216[(alu51+2097153)] = buf0[5];
  data0_16777216[(alu51+2097154)] = buf0[9];
  data0_16777216[(alu51+2097155)] = buf0[13];
  data0_16777216[(alu51+3)] = buf0[12];
  data0_16777216[(alu51+4194304)] = buf0[2];
  data0_16777216[(alu51+4194305)] = buf0[6];
  data0_16777216[(alu51+4194306)] = buf0[10];
  data0_16777216[(alu51+4194307)] = buf0[14];
  data0_16777216[(alu51+6291456)] = buf0[3];
  data0_16777216[(alu51+6291457)] = buf0[7];
  data0_16777216[(alu51+6291458)] = buf0[11];
  data0_16777216[(alu51+6291459)] = buf0[15];
}`;

const r_1024_16_1024 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 1024 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 1024; Lidx0++) {
    var val0 = data1_16777216[(bitcast<i32>((bitcast<u32>(lidx0)<<10u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<14u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_1024[gidx0] = buf1[0];
  }
}`;

const r_8_16_8 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 8; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<3u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<7u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = (buf1[0]*4.76837158203125e-07f);
  }
}`;

const r_8_128_16_1024 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 8 */
  var val0 = data2_8[gidx1];
  var gidx0 = i32(gindex.x); /* 128 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 1024; Lidx0++) {
    var val1 = data1_16777216[(bitcast<i32>((bitcast<u32>(lidx0)<<10u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<14u))+bitcast<i32>((cast0<<21u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_1024[(bitcast<i32>((cast0<<7u))+gidx0)] = buf1[0];
  }
}`;

const r_8_16_8_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 8; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<3u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<7u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = sqrt(((buf1[0]*4.76837158203125e-07f)+9.999999747378752e-06f));
  }
}`;

const r_8_64_8_8_16_4_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_2097152:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,4>;
  var gidx2 = i32(gindex.z); /* 8 */
  var val0 = data2_8[gidx2];
  var val1 = data3_8[gidx2];
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(gidx1);
  var cast2 = bitcast<i32>((cast1<<12u));
  var cast3 = bitcast<u32>(gidx2);
  var cast4 = bitcast<i32>((cast3<<18u));
  var cast5 = bitcast<u32>(lidx0);
  var cast6 = bitcast<u32>(lidx1);
  var cast7 = bitcast<i32>((cast6<<3u));
  var alu0 = (1/val1);
  var alu1 = (0<lidx1);
  var alu2 = (0<(gidx0+lidx0));
  buf0[0] = (f32(-INFINITY));
  buf0[1] = (f32(-INFINITY));
  buf0[2] = (f32(-INFINITY));
  buf0[3] = (f32(-INFINITY));
  for (var Lidx0 = 0; Lidx0 < 3; Lidx0++) {
    var cast8 = bitcast<u32>(Lidx0);
    var alu7 = (gidx1+Lidx0);
    var alu8 = (0<alu7);
    var alu9 = (alu1&alu8);
    var val2 = select(0.0f, data1_16777216[(bitcast<i32>((bitcast<u32>(((bitcast<i32>((cast0<<8u))+bitcast<i32>((cast5<<5u))+lidx1+(cast2+bitcast<i32>((cast8<<11u)))+cast4+2095103)&2097151))<<3u))+7)], alu9);
    var alu10 = (bitcast<i32>((bitcast<u32>(((bitcast<i32>((cast0<<3u))+lidx0+bitcast<i32>((cast1<<7u))+bitcast<i32>((cast8<<6u))+bitcast<i32>((cast3<<13u))+65471)&65535))<<8u))+cast7);
    var val3 = select(0.0f, data1_16777216[(alu10+127)], (alu1&alu2&alu8));
    var alu11 = (alu2&alu8);
    var val4 = select(0.0f, data1_16777216[(alu10+128)], alu11);
    var val5 = select(0.0f, data1_16777216[(alu10+129)], alu11);
    var val6 = select(0.0f, data1_16777216[(alu10+130)], alu11);
    var val7 = select(0.0f, data1_16777216[(alu10+131)], alu11);
    var val8 = select(0.0f, data1_16777216[(alu10+132)], alu11);
    var val9 = select(0.0f, data1_16777216[(alu10+133)], alu11);
    var val10 = select(0.0f, data1_16777216[(alu10+134)], alu11);
    var val11 = select(0.0f, data1_16777216[(alu10+135)], alu11);
    var alu12 = (bitcast<i32>((cast0<<11u))+bitcast<i32>((cast5<<8u))+cast7+(bitcast<i32>((cast1<<15u))+bitcast<i32>((cast8<<14u)))+bitcast<i32>((cast3<<21u)));
    var val12 = select(0.0f, data1_16777216[(alu12+i32(-16249))], alu8);
    var val13 = select(0.0f, data1_16777216[(alu12+i32(-16250))], alu8);
    var val14 = select(0.0f, data1_16777216[(alu12+i32(-16251))], alu8);
    var val15 = select(0.0f, data1_16777216[(alu12+i32(-16252))], alu8);
    var val16 = select(0.0f, data1_16777216[(alu12+i32(-16253))], alu8);
    var val17 = select(0.0f, data1_16777216[(alu12+i32(-16254))], alu8);
    var val18 = select(0.0f, data1_16777216[(alu12+i32(-16255))], alu8);
    var val19 = select(0.0f, data1_16777216[(alu12+i32(-16256))], alu8);
    var val20 = select(0.0f, data1_16777216[(alu12+i32(-16257))], alu9);
    var val21 = select(0.0f, data1_16777216[(alu12+i32(-16377))], alu8);
    var val22 = select(0.0f, data1_16777216[(alu12+i32(-16378))], alu8);
    var val23 = select(0.0f, data1_16777216[(alu12+i32(-16379))], alu8);
    var val24 = select(0.0f, data1_16777216[(alu12+i32(-16380))], alu8);
    var val25 = select(0.0f, data1_16777216[(alu12+i32(-16381))], alu8);
    var val26 = select(0.0f, data1_16777216[(alu12+i32(-16382))], alu8);
    var val27 = select(0.0f, data1_16777216[(alu12+i32(-16383))], alu8);
    var val28 = select(0.0f, data1_16777216[(alu12+i32(-16384))], alu8);
    var val29 = buf0[0];
    var val30 = buf0[1];
    var val31 = buf0[2];
    var val32 = buf0[3];
    var alu13 = ((val2-val0)*alu0);
    var alu14 = ((val3-val0)*alu0);
    var alu15 = ((val4-val0)*alu0);
    var alu16 = ((val5-val0)*alu0);
    var alu17 = ((val6-val0)*alu0);
    var alu18 = ((val7-val0)*alu0);
    var alu19 = ((val8-val0)*alu0);
    var alu20 = ((val9-val0)*alu0);
    var alu21 = ((val10-val0)*alu0);
    var alu22 = ((val11-val0)*alu0);
    var alu23 = ((val12-val0)*alu0);
    var alu24 = ((val13-val0)*alu0);
    var alu25 = ((val14-val0)*alu0);
    var alu26 = ((val15-val0)*alu0);
    var alu27 = ((val16-val0)*alu0);
    var alu28 = ((val17-val0)*alu0);
    var alu29 = ((val18-val0)*alu0);
    var alu30 = ((val19-val0)*alu0);
    var alu31 = ((val20-val0)*alu0);
    var alu32 = ((val21-val0)*alu0);
    var alu33 = ((val22-val0)*alu0);
    var alu34 = ((val23-val0)*alu0);
    var alu35 = ((val24-val0)*alu0);
    var alu36 = ((val25-val0)*alu0);
    var alu37 = ((val26-val0)*alu0);
    var alu38 = ((val27-val0)*alu0);
    var alu39 = ((val28-val0)*alu0);
    var alu40 = (alu7<1);
    var alu41 = (alu8&alu2);
    var alu42 = (alu41&alu1);
    var alu43 = select(0.0f,alu14,(0.0f<alu14));
    var alu44 = select(0.0f,alu15,(0.0f<alu15));
    var alu45 = select(0.0f,alu44,alu41);
    var alu46 = select((f32(-INFINITY)),alu45,alu41);
    var alu47 = select(0.0f,alu43,alu42);
    var alu48 = select((f32(-INFINITY)),alu47,alu42);
    var alu49 = select(0.0f,alu16,(0.0f<alu16));
    var alu50 = select(alu48,alu46,(alu48<alu46));
    var alu51 = select(0.0f,alu49,alu41);
    var alu52 = select((f32(-INFINITY)),alu51,alu41);
    var alu53 = (alu8&alu1);
    var alu54 = select(0.0f,alu13,(0.0f<alu13));
    var alu55 = select(alu50,alu52,(alu50<alu52));
    var alu56 = select(0.0f,alu54,alu53);
    var alu57 = select((f32(-INFINITY)),alu56,alu53);
    var alu58 = select(0.0f,alu39,(0.0f<alu39));
    var alu59 = select(alu58,0.0f,alu40);
    var alu60 = select(alu59,(f32(-INFINITY)),alu40);
    var alu61 = select(alu55,alu57,(alu55<alu57));
    var alu62 = select(0.0f,alu38,(0.0f<alu38));
    var alu63 = select(alu62,0.0f,alu40);
    var alu64 = select(alu63,(f32(-INFINITY)),alu40);
    var alu65 = select(alu61,alu60,(alu61<alu60));
    var alu66 = select(0.0f,alu31,(0.0f<alu31));
    var alu67 = select(alu65,alu64,(alu65<alu64));
    var alu68 = select(0.0f,alu66,alu53);
    var alu69 = select((f32(-INFINITY)),alu68,alu53);
    var alu70 = select(0.0f,alu30,(0.0f<alu30));
    var alu71 = select(alu70,0.0f,alu40);
    var alu72 = select(alu71,(f32(-INFINITY)),alu40);
    var alu73 = select(alu67,alu69,(alu67<alu69));
    var alu74 = select(0.0f,alu29,(0.0f<alu29));
    var alu75 = select(alu74,0.0f,alu40);
    var alu76 = select(alu75,(f32(-INFINITY)),alu40);
    var alu77 = select(alu73,alu72,(alu73<alu72));
    var alu78 = select(alu77,alu76,(alu77<alu76));
    var alu79 = select(0.0f,alu17,(0.0f<alu17));
    var alu80 = select(0.0f,alu18,(0.0f<alu18));
    var alu81 = select(alu49,alu79,(alu49<alu79));
    var alu82 = select(alu81,alu80,(alu81<alu80));
    var alu83 = select(0.0f,alu82,alu41);
    var alu84 = select((f32(-INFINITY)),alu83,alu41);
    var alu85 = select(0.0f,alu37,(0.0f<alu37));
    var alu86 = select(alu85,0.0f,alu40);
    var alu87 = select(alu86,(f32(-INFINITY)),alu40);
    var alu88 = select(alu84,alu64,(alu84<alu64));
    var alu89 = select(0.0f,alu36,(0.0f<alu36));
    var alu90 = select(alu89,0.0f,alu40);
    var alu91 = select(alu90,(f32(-INFINITY)),alu40);
    var alu92 = select(alu88,alu87,(alu88<alu87));
    var alu93 = select(alu92,alu91,(alu92<alu91));
    var alu94 = select(0.0f,alu28,(0.0f<alu28));
    var alu95 = select(alu94,0.0f,alu40);
    var alu96 = select(alu95,(f32(-INFINITY)),alu40);
    var alu97 = select(alu93,alu76,(alu93<alu76));
    var alu98 = select(0.0f,alu27,(0.0f<alu27));
    var alu99 = select(alu98,0.0f,alu40);
    var alu100 = select(alu99,(f32(-INFINITY)),alu40);
    var alu101 = select(alu97,alu96,(alu97<alu96));
    var alu102 = select(alu101,alu100,(alu101<alu100));
    var alu103 = select(0.0f,alu19,(0.0f<alu19));
    var alu104 = select(0.0f,alu20,(0.0f<alu20));
    var alu105 = select(alu80,alu103,(alu80<alu103));
    var alu106 = select(alu105,alu104,(alu105<alu104));
    var alu107 = select(0.0f,alu106,alu41);
    var alu108 = select((f32(-INFINITY)),alu107,alu41);
    var alu109 = select(0.0f,alu35,(0.0f<alu35));
    var alu110 = select(alu109,0.0f,alu40);
    var alu111 = select(alu110,(f32(-INFINITY)),alu40);
    var alu112 = select(alu108,alu91,(alu108<alu91));
    var alu113 = select(0.0f,alu34,(0.0f<alu34));
    var alu114 = select(alu113,0.0f,alu40);
    var alu115 = select(alu114,(f32(-INFINITY)),alu40);
    var alu116 = select(alu112,alu111,(alu112<alu111));
    var alu117 = select(alu116,alu115,(alu116<alu115));
    var alu118 = select(0.0f,alu26,(0.0f<alu26));
    var alu119 = select(alu118,0.0f,alu40);
    var alu120 = select(alu119,(f32(-INFINITY)),alu40);
    var alu121 = select(alu117,alu100,(alu117<alu100));
    var alu122 = select(0.0f,alu25,(0.0f<alu25));
    var alu123 = select(alu122,0.0f,alu40);
    var alu124 = select(alu123,(f32(-INFINITY)),alu40);
    var alu125 = select(alu121,alu120,(alu121<alu120));
    var alu126 = select(alu125,alu124,(alu125<alu124));
    var alu127 = select(0.0f,alu21,(0.0f<alu21));
    var alu128 = select(0.0f,alu22,(0.0f<alu22));
    var alu129 = select(alu104,alu127,(alu104<alu127));
    var alu130 = select(alu129,alu128,(alu129<alu128));
    var alu131 = select(0.0f,alu130,alu41);
    var alu132 = select((f32(-INFINITY)),alu131,alu41);
    var alu133 = select(0.0f,alu33,(0.0f<alu33));
    var alu134 = select(alu133,0.0f,alu40);
    var alu135 = select(alu134,(f32(-INFINITY)),alu40);
    var alu136 = select(alu132,alu115,(alu132<alu115));
    var alu137 = select(0.0f,alu32,(0.0f<alu32));
    var alu138 = select(alu137,0.0f,alu40);
    var alu139 = select(alu138,(f32(-INFINITY)),alu40);
    var alu140 = select(alu136,alu135,(alu136<alu135));
    var alu141 = select(alu140,alu139,(alu140<alu139));
    var alu142 = select(0.0f,alu24,(0.0f<alu24));
    var alu143 = select(alu142,0.0f,alu40);
    var alu144 = select(alu143,(f32(-INFINITY)),alu40);
    var alu145 = select(alu141,alu124,(alu141<alu124));
    var alu146 = select(0.0f,alu23,(0.0f<alu23));
    var alu147 = select(alu146,0.0f,alu40);
    var alu148 = select(alu147,(f32(-INFINITY)),alu40);
    var alu149 = select(alu145,alu144,(alu145<alu144));
    var alu150 = select(alu149,alu148,(alu149<alu148));
    var alu151 = select(val29,alu78,(val29<alu78));
    var alu152 = select(val30,alu102,(val30<alu102));
    var alu153 = select(val31,alu126,(val31<alu126));
    var alu154 = select(val32,alu150,(val32<alu150));
    buf0[0] = alu151;
    buf0[1] = alu152;
    buf0[2] = alu153;
    buf0[3] = alu154;
  }
  var alu160 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast5<<6u))+bitcast<i32>((cast6<<2u))+cast2+cast4);
  data0_2097152[alu160] = buf0[0];
  data0_2097152[(alu160+1)] = buf0[1];
  data0_2097152[(alu160+2)] = buf0[2];
  data0_2097152[(alu160+3)] = buf0[3];
}`;

const r_4_64_8_8_16_4_4_2_8_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_2097152:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_2097152:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_6912:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var gidx2 = i32(gindex.z); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<12u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<15);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<3u))+lidx0)<63);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0_0 = 0; Lidx0_0 < 2; Lidx0_0++) {
    var alu21 = (Lidx0_0<1);
    for (var Lidx0_1 = 0; Lidx0_1 < 8; Lidx0_1++) {
      for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
        var alu22 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<12u)))+bitcast<i32>((bitcast<u32>(Lidx0_1)<<18u)));
        var alu23 = (alu22+i32(-4028));
        var alu24 = (gidx1+Lidx1);
        var alu25 = ((0<alu24)&(alu24<65));
        var alu26 = (alu1&alu4&alu25);
        var val0 = select(0.0f, data1_2097152[alu23], alu26);
        var alu27 = (alu22+i32(-4029));
        var alu28 = (alu4&alu25);
        var val1 = select(0.0f, data1_2097152[alu27], alu28);
        var alu29 = (alu22+i32(-4030));
        var val2 = select(0.0f, data1_2097152[alu29], alu28);
        var alu30 = (alu22+i32(-4031));
        var val3 = select(0.0f, data1_2097152[alu30], alu28);
        var alu31 = (alu22+i32(-4032));
        var val4 = select(0.0f, data1_2097152[alu31], alu28);
        var alu32 = (alu22+i32(-4033));
        var alu33 = (alu2&alu4&alu25);
        var val5 = select(0.0f, data1_2097152[alu32], alu33);
        var alu34 = (alu22+i32(-4092));
        var alu35 = (alu1&alu25);
        var val6 = select(0.0f, data1_2097152[alu34], alu35);
        var alu36 = (alu22+i32(-4093));
        var val7 = select(0.0f, data1_2097152[alu36], alu25);
        var alu37 = (alu22+i32(-4094));
        var val8 = select(0.0f, data1_2097152[alu37], alu25);
        var alu38 = (alu22+i32(-4095));
        var val9 = select(0.0f, data1_2097152[alu38], alu25);
        var alu39 = (alu22+i32(-4096));
        var val10 = select(0.0f, data1_2097152[alu39], alu25);
        var alu40 = (alu22+i32(-4097));
        var alu41 = (alu2&alu25);
        var val11 = select(0.0f, data1_2097152[alu40], alu41);
        var alu42 = (alu22+i32(-4156));
        var alu43 = (alu1&alu3&alu25);
        var val12 = select(0.0f, data1_2097152[alu42], alu43);
        var alu44 = (alu22+i32(-4157));
        var alu45 = (alu3&alu25);
        var val13 = select(0.0f, data1_2097152[alu44], alu45);
        var alu46 = (alu22+i32(-4158));
        var val14 = select(0.0f, data1_2097152[alu46], alu45);
        var alu47 = (alu22+i32(-4159));
        var val15 = select(0.0f, data1_2097152[alu47], alu45);
        var alu48 = (alu22+i32(-4160));
        var val16 = select(0.0f, data1_2097152[alu48], alu45);
        var alu49 = (alu22+i32(-4161));
        var alu50 = (alu2&alu3&alu25);
        var val17 = select(0.0f, data1_2097152[alu49], alu50);
        var val18 = select(0.0f, data2_2097152[alu23], alu26);
        var val19 = select(0.0f, data2_2097152[alu27], alu28);
        var val20 = select(0.0f, data2_2097152[alu29], alu28);
        var val21 = select(0.0f, data2_2097152[alu30], alu28);
        var val22 = select(0.0f, data2_2097152[alu31], alu28);
        var val23 = select(0.0f, data2_2097152[alu32], alu33);
        var val24 = select(0.0f, data2_2097152[alu34], alu35);
        var val25 = select(0.0f, data2_2097152[alu36], alu25);
        var val26 = select(0.0f, data2_2097152[alu37], alu25);
        var val27 = select(0.0f, data2_2097152[alu38], alu25);
        var val28 = select(0.0f, data2_2097152[alu39], alu25);
        var val29 = select(0.0f, data2_2097152[alu40], alu41);
        var val30 = select(0.0f, data2_2097152[alu42], alu43);
        var val31 = select(0.0f, data2_2097152[alu44], alu45);
        var val32 = select(0.0f, data2_2097152[alu46], alu45);
        var val33 = select(0.0f, data2_2097152[alu47], alu45);
        var val34 = select(0.0f, data2_2097152[alu48], alu45);
        var val35 = select(0.0f, data2_2097152[alu49], alu50);
        var alu51 = ((Lidx0_0*216)+(Lidx0_1*27)+(Lidx1*9)+(gidx2*1728));
        var val36 = data3_6912[(alu51+1)];
        var val37 = data3_6912[(alu51+1296)];
        var val38 = data3_6912[(alu51+1297)];
        var val39 = data3_6912[(alu51+1298)];
        var val40 = data3_6912[(alu51+1299)];
        var val41 = data3_6912[(alu51+1300)];
        var val42 = data3_6912[(alu51+1301)];
        var val43 = data3_6912[(alu51+1302)];
        var val44 = data3_6912[(alu51+1303)];
        var val45 = data3_6912[(alu51+1304)];
        var val46 = data3_6912[(alu51+2)];
        var val47 = data3_6912[(alu51+3)];
        var val48 = data3_6912[(alu51+4)];
        var val49 = data3_6912[(alu51+432)];
        var val50 = data3_6912[(alu51+433)];
        var val51 = data3_6912[(alu51+434)];
        var val52 = data3_6912[(alu51+435)];
        var val53 = data3_6912[(alu51+436)];
        var val54 = data3_6912[(alu51+437)];
        var val55 = data3_6912[(alu51+438)];
        var val56 = data3_6912[(alu51+439)];
        var val57 = data3_6912[(alu51+440)];
        var val58 = data3_6912[(alu51+5)];
        var val59 = data3_6912[(alu51+6)];
        var val60 = data3_6912[(alu51+7)];
        var val61 = data3_6912[(alu51+8)];
        var val62 = data3_6912[(alu51+864)];
        var val63 = data3_6912[(alu51+865)];
        var val64 = data3_6912[(alu51+866)];
        var val65 = data3_6912[(alu51+867)];
        var val66 = data3_6912[(alu51+868)];
        var val67 = data3_6912[(alu51+869)];
        var val68 = data3_6912[(alu51+870)];
        var val69 = data3_6912[(alu51+871)];
        var val70 = data3_6912[(alu51+872)];
        var val71 = data3_6912[alu51];
        var alu52 = (alu25&alu3);
        var alu53 = select(val34,val16,alu21);
        var alu54 = select(0.0f,alu53,alu52);
        var alu55 = select(val35,val17,alu21);
        var alu56 = select(0.0f,alu55,(alu52&alu2));
        var alu57 = select(val33,val15,alu21);
        var alu58 = select(0.0f,alu57,alu52);
        var alu59 = select(val29,val11,alu21);
        var alu60 = select(0.0f,alu59,(alu25&alu2));
        var alu61 = select(val28,val10,alu21);
        var alu62 = select(0.0f,alu61,alu25);
        var alu63 = select(val27,val9,alu21);
        var alu64 = select(0.0f,alu63,alu25);
        var alu65 = (alu25&alu4);
        var alu66 = select(val23,val5,alu21);
        var alu67 = select(0.0f,alu66,(alu65&alu2));
        var alu68 = select(val22,val4,alu21);
        var alu69 = select(0.0f,alu68,alu65);
        var alu70 = select(val21,val3,alu21);
        var alu71 = select(0.0f,alu70,alu65);
        var alu72 = select(val32,val14,alu21);
        var alu73 = select(0.0f,alu72,alu52);
        var alu74 = select(val31,val13,alu21);
        var alu75 = select(0.0f,alu74,alu52);
        var alu76 = select(val26,val8,alu21);
        var alu77 = select(0.0f,alu76,alu25);
        var alu78 = select(val25,val7,alu21);
        var alu79 = select(0.0f,alu78,alu25);
        var alu80 = select(val20,val2,alu21);
        var alu81 = select(0.0f,alu80,alu65);
        var alu82 = select(val19,val1,alu21);
        var alu83 = select(0.0f,alu82,alu65);
        var alu84 = select(val30,val12,alu21);
        var alu85 = select(0.0f,alu84,(alu52&alu1));
        var alu86 = select(val24,val6,alu21);
        var alu87 = select(0.0f,alu86,(alu25&alu1));
        var alu88 = select(val18,val0,alu21);
        var alu89 = select(0.0f,alu88,(alu65&alu1));
        buf0[0] = (buf0[0]+(alu56*val71)+(alu54*val36)+(alu58*val46)+(alu60*val47)+(alu62*val48)+(alu64*val58)+(alu67*val59)+(alu69*val60)+(alu71*val61));
        buf0[1] = (buf0[1]+(alu56*val49)+(alu54*val50)+(alu58*val51)+(alu60*val52)+(alu62*val53)+(alu64*val54)+(alu67*val55)+(alu69*val56)+(alu71*val57));
        buf0[10] = (buf0[10]+(alu58*val62)+(alu73*val63)+(alu75*val64)+(alu64*val65)+(alu77*val66)+(alu79*val67)+(alu71*val68)+(alu81*val69)+(alu83*val70));
        buf0[11] = (buf0[11]+(alu58*val37)+(alu73*val38)+(alu75*val39)+(alu64*val40)+(alu77*val41)+(alu79*val42)+(alu71*val43)+(alu81*val44)+(alu83*val45));
        buf0[12] = (buf0[12]+(alu73*val71)+(alu75*val36)+(alu85*val46)+(alu77*val47)+(alu79*val48)+(alu87*val58)+(alu81*val59)+(alu83*val60)+(alu89*val61));
        buf0[13] = (buf0[13]+(alu73*val49)+(alu75*val50)+(alu85*val51)+(alu77*val52)+(alu79*val53)+(alu87*val54)+(alu81*val55)+(alu83*val56)+(alu89*val57));
        buf0[14] = (buf0[14]+(alu73*val62)+(alu75*val63)+(alu85*val64)+(alu77*val65)+(alu79*val66)+(alu87*val67)+(alu81*val68)+(alu83*val69)+(alu89*val70));
        buf0[15] = (buf0[15]+(alu73*val37)+(alu75*val38)+(alu85*val39)+(alu77*val40)+(alu79*val41)+(alu87*val42)+(alu81*val43)+(alu83*val44)+(alu89*val45));
        buf0[2] = (buf0[2]+(alu56*val62)+(alu54*val63)+(alu58*val64)+(alu60*val65)+(alu62*val66)+(alu64*val67)+(alu67*val68)+(alu69*val69)+(alu71*val70));
        buf0[3] = (buf0[3]+(alu56*val37)+(alu54*val38)+(alu58*val39)+(alu60*val40)+(alu62*val41)+(alu64*val42)+(alu67*val43)+(alu69*val44)+(alu71*val45));
        buf0[4] = (buf0[4]+(alu54*val71)+(alu58*val36)+(alu73*val46)+(alu62*val47)+(alu64*val48)+(alu77*val58)+(alu69*val59)+(alu71*val60)+(alu81*val61));
        buf0[5] = (buf0[5]+(alu54*val49)+(alu58*val50)+(alu73*val51)+(alu62*val52)+(alu64*val53)+(alu77*val54)+(alu69*val55)+(alu71*val56)+(alu81*val57));
        buf0[6] = (buf0[6]+(alu54*val62)+(alu58*val63)+(alu73*val64)+(alu62*val65)+(alu64*val66)+(alu77*val67)+(alu69*val68)+(alu71*val69)+(alu81*val70));
        buf0[7] = (buf0[7]+(alu54*val37)+(alu58*val38)+(alu73*val39)+(alu62*val40)+(alu64*val41)+(alu77*val42)+(alu69*val43)+(alu71*val44)+(alu81*val45));
        buf0[8] = (buf0[8]+(alu58*val71)+(alu73*val36)+(alu75*val46)+(alu64*val47)+(alu77*val48)+(alu79*val58)+(alu71*val59)+(alu81*val60)+(alu83*val61));
        buf0[9] = (buf0[9]+(alu58*val49)+(alu73*val50)+(alu75*val51)+(alu64*val52)+(alu77*val53)+(alu79*val54)+(alu71*val55)+(alu81*val56)+(alu83*val57));
      }
    }
  }
  var alu109 = (alu0+cast1+bitcast<i32>((bitcast<u32>(gidx2)<<20u)));
  data0_4194304[alu109] = buf0[0];
  data0_4194304[(alu109+1)] = buf0[4];
  data0_4194304[(alu109+2)] = buf0[8];
  data0_4194304[(alu109+262144)] = buf0[1];
  data0_4194304[(alu109+262145)] = buf0[5];
  data0_4194304[(alu109+262146)] = buf0[9];
  data0_4194304[(alu109+262147)] = buf0[13];
  data0_4194304[(alu109+3)] = buf0[12];
  data0_4194304[(alu109+524288)] = buf0[2];
  data0_4194304[(alu109+524289)] = buf0[6];
  data0_4194304[(alu109+524290)] = buf0[10];
  data0_4194304[(alu109+524291)] = buf0[14];
  data0_4194304[(alu109+786432)] = buf0[3];
  data0_4194304[(alu109+786433)] = buf0[7];
  data0_4194304[(alu109+786434)] = buf0[11];
  data0_4194304[(alu109+786435)] = buf0[15];
}`;

const r_1024_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 1024 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_4194304[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_1024[gidx0] = buf1[0];
  }
}`;

const r_16_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = (buf1[0]*3.814697265625e-06f);
  }
}`;

const r_16_64_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 16 */
  var val0 = data2_16[gidx1];
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_4194304[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u))+bitcast<i32>((cast0<<18u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_1024[(bitcast<i32>((cast0<<6u))+gidx0)] = buf1[0];
  }
}`;

const r_16_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = sqrt(((buf1[0]*3.814697265625e-06f)+9.999999747378752e-06f));
  }
}`;

const r_4_64_8_8_16_4_4_16_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_6912:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var gidx2 = i32(gindex.z); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<12u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<15);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<3u))+lidx0)<63);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var val0 = data2_16[Lidx0];
    var val1 = data3_16[Lidx0];
    var alu21 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<12u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<18u)));
      var alu23 = (gidx1+Lidx1);
      var alu24 = ((0<alu23)&(alu23<65));
      var val2 = select(0.0f, data1_4194304[(alu22+i32(-4028))], (alu1&alu4&alu24));
      var alu25 = (alu4&alu24);
      var val3 = select(0.0f, data1_4194304[(alu22+i32(-4029))], alu25);
      var val4 = select(0.0f, data1_4194304[(alu22+i32(-4030))], alu25);
      var val5 = select(0.0f, data1_4194304[(alu22+i32(-4031))], alu25);
      var val6 = select(0.0f, data1_4194304[(alu22+i32(-4032))], alu25);
      var val7 = select(0.0f, data1_4194304[(alu22+i32(-4033))], (alu2&alu4&alu24));
      var val8 = select(0.0f, data1_4194304[(alu22+i32(-4092))], (alu1&alu24));
      var val9 = select(0.0f, data1_4194304[(alu22+i32(-4093))], alu24);
      var val10 = select(0.0f, data1_4194304[(alu22+i32(-4094))], alu24);
      var val11 = select(0.0f, data1_4194304[(alu22+i32(-4095))], alu24);
      var val12 = select(0.0f, data1_4194304[(alu22+i32(-4096))], alu24);
      var val13 = select(0.0f, data1_4194304[(alu22+i32(-4097))], (alu2&alu24));
      var val14 = select(0.0f, data1_4194304[(alu22+i32(-4156))], (alu1&alu3&alu24));
      var alu26 = (alu3&alu24);
      var val15 = select(0.0f, data1_4194304[(alu22+i32(-4157))], alu26);
      var val16 = select(0.0f, data1_4194304[(alu22+i32(-4158))], alu26);
      var val17 = select(0.0f, data1_4194304[(alu22+i32(-4159))], alu26);
      var val18 = select(0.0f, data1_4194304[(alu22+i32(-4160))], alu26);
      var val19 = select(0.0f, data1_4194304[(alu22+i32(-4161))], (alu2&alu3&alu24));
      var alu27 = ((Lidx0*27)+(Lidx1*9)+(gidx2*1728));
      var val20 = data4_6912[(alu27+1)];
      var val21 = data4_6912[(alu27+1296)];
      var val22 = data4_6912[(alu27+1297)];
      var val23 = data4_6912[(alu27+1298)];
      var val24 = data4_6912[(alu27+1299)];
      var val25 = data4_6912[(alu27+1300)];
      var val26 = data4_6912[(alu27+1301)];
      var val27 = data4_6912[(alu27+1302)];
      var val28 = data4_6912[(alu27+1303)];
      var val29 = data4_6912[(alu27+1304)];
      var val30 = data4_6912[(alu27+2)];
      var val31 = data4_6912[(alu27+3)];
      var val32 = data4_6912[(alu27+4)];
      var val33 = data4_6912[(alu27+432)];
      var val34 = data4_6912[(alu27+433)];
      var val35 = data4_6912[(alu27+434)];
      var val36 = data4_6912[(alu27+435)];
      var val37 = data4_6912[(alu27+436)];
      var val38 = data4_6912[(alu27+437)];
      var val39 = data4_6912[(alu27+438)];
      var val40 = data4_6912[(alu27+439)];
      var val41 = data4_6912[(alu27+440)];
      var val42 = data4_6912[(alu27+5)];
      var val43 = data4_6912[(alu27+6)];
      var val44 = data4_6912[(alu27+7)];
      var val45 = data4_6912[(alu27+8)];
      var val46 = data4_6912[(alu27+864)];
      var val47 = data4_6912[(alu27+865)];
      var val48 = data4_6912[(alu27+866)];
      var val49 = data4_6912[(alu27+867)];
      var val50 = data4_6912[(alu27+868)];
      var val51 = data4_6912[(alu27+869)];
      var val52 = data4_6912[(alu27+870)];
      var val53 = data4_6912[(alu27+871)];
      var val54 = data4_6912[(alu27+872)];
      var val55 = data4_6912[alu27];
      var alu28 = ((val18-val0)*alu21);
      var alu29 = ((val19-val0)*alu21);
      var alu30 = (alu24&alu3);
      var alu31 = select(0.0f,alu28,(0.0f<alu28));
      var alu32 = select(0.0f,alu31,alu30);
      var alu33 = select(0.0f,alu29,(0.0f<alu29));
      var alu34 = select(0.0f,alu33,(alu30&alu2));
      var alu35 = ((val17-val0)*alu21);
      var alu36 = select(0.0f,alu35,(0.0f<alu35));
      var alu37 = select(0.0f,alu36,alu30);
      var alu38 = ((val13-val0)*alu21);
      var alu39 = select(0.0f,alu38,(0.0f<alu38));
      var alu40 = select(0.0f,alu39,(alu24&alu2));
      var alu41 = ((val12-val0)*alu21);
      var alu42 = select(0.0f,alu41,(0.0f<alu41));
      var alu43 = select(0.0f,alu42,alu24);
      var alu44 = ((val11-val0)*alu21);
      var alu45 = select(0.0f,alu44,(0.0f<alu44));
      var alu46 = select(0.0f,alu45,alu24);
      var alu47 = ((val7-val0)*alu21);
      var alu48 = (alu24&alu4);
      var alu49 = select(0.0f,alu47,(0.0f<alu47));
      var alu50 = select(0.0f,alu49,(alu48&alu2));
      var alu51 = ((val6-val0)*alu21);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu48);
      var alu54 = ((val5-val0)*alu21);
      var alu55 = select(0.0f,alu54,(0.0f<alu54));
      var alu56 = select(0.0f,alu55,alu48);
      var alu57 = ((val16-val0)*alu21);
      var alu58 = select(0.0f,alu57,(0.0f<alu57));
      var alu59 = select(0.0f,alu58,alu30);
      var alu60 = ((val15-val0)*alu21);
      var alu61 = select(0.0f,alu60,(0.0f<alu60));
      var alu62 = select(0.0f,alu61,alu30);
      var alu63 = ((val10-val0)*alu21);
      var alu64 = select(0.0f,alu63,(0.0f<alu63));
      var alu65 = select(0.0f,alu64,alu24);
      var alu66 = ((val9-val0)*alu21);
      var alu67 = select(0.0f,alu66,(0.0f<alu66));
      var alu68 = select(0.0f,alu67,alu24);
      var alu69 = ((val4-val0)*alu21);
      var alu70 = select(0.0f,alu69,(0.0f<alu69));
      var alu71 = select(0.0f,alu70,alu48);
      var alu72 = ((val3-val0)*alu21);
      var alu73 = select(0.0f,alu72,(0.0f<alu72));
      var alu74 = select(0.0f,alu73,alu48);
      var alu75 = ((val14-val0)*alu21);
      var alu76 = select(0.0f,alu75,(0.0f<alu75));
      var alu77 = select(0.0f,alu76,(alu30&alu1));
      var alu78 = ((val8-val0)*alu21);
      var alu79 = select(0.0f,alu78,(0.0f<alu78));
      var alu80 = select(0.0f,alu79,(alu24&alu1));
      var alu81 = ((val2-val0)*alu21);
      var alu82 = select(0.0f,alu81,(0.0f<alu81));
      var alu83 = select(0.0f,alu82,(alu48&alu1));
      buf0[0] = (buf0[0]+(alu34*val55)+(alu32*val20)+(alu37*val30)+(alu40*val31)+(alu43*val32)+(alu46*val42)+(alu50*val43)+(alu53*val44)+(alu56*val45));
      buf0[1] = (buf0[1]+(alu34*val33)+(alu32*val34)+(alu37*val35)+(alu40*val36)+(alu43*val37)+(alu46*val38)+(alu50*val39)+(alu53*val40)+(alu56*val41));
      buf0[10] = (buf0[10]+(alu37*val46)+(alu59*val47)+(alu62*val48)+(alu46*val49)+(alu65*val50)+(alu68*val51)+(alu56*val52)+(alu71*val53)+(alu74*val54));
      buf0[11] = (buf0[11]+(alu37*val21)+(alu59*val22)+(alu62*val23)+(alu46*val24)+(alu65*val25)+(alu68*val26)+(alu56*val27)+(alu71*val28)+(alu74*val29));
      buf0[12] = (buf0[12]+(alu59*val55)+(alu62*val20)+(alu77*val30)+(alu65*val31)+(alu68*val32)+(alu80*val42)+(alu71*val43)+(alu74*val44)+(alu83*val45));
      buf0[13] = (buf0[13]+(alu59*val33)+(alu62*val34)+(alu77*val35)+(alu65*val36)+(alu68*val37)+(alu80*val38)+(alu71*val39)+(alu74*val40)+(alu83*val41));
      buf0[14] = (buf0[14]+(alu59*val46)+(alu62*val47)+(alu77*val48)+(alu65*val49)+(alu68*val50)+(alu80*val51)+(alu71*val52)+(alu74*val53)+(alu83*val54));
      buf0[15] = (buf0[15]+(alu59*val21)+(alu62*val22)+(alu77*val23)+(alu65*val24)+(alu68*val25)+(alu80*val26)+(alu71*val27)+(alu74*val28)+(alu83*val29));
      buf0[2] = (buf0[2]+(alu34*val46)+(alu32*val47)+(alu37*val48)+(alu40*val49)+(alu43*val50)+(alu46*val51)+(alu50*val52)+(alu53*val53)+(alu56*val54));
      buf0[3] = (buf0[3]+(alu34*val21)+(alu32*val22)+(alu37*val23)+(alu40*val24)+(alu43*val25)+(alu46*val26)+(alu50*val27)+(alu53*val28)+(alu56*val29));
      buf0[4] = (buf0[4]+(alu32*val55)+(alu37*val20)+(alu59*val30)+(alu43*val31)+(alu46*val32)+(alu65*val42)+(alu53*val43)+(alu56*val44)+(alu71*val45));
      buf0[5] = (buf0[5]+(alu32*val33)+(alu37*val34)+(alu59*val35)+(alu43*val36)+(alu46*val37)+(alu65*val38)+(alu53*val39)+(alu56*val40)+(alu71*val41));
      buf0[6] = (buf0[6]+(alu32*val46)+(alu37*val47)+(alu59*val48)+(alu43*val49)+(alu46*val50)+(alu65*val51)+(alu53*val52)+(alu56*val53)+(alu71*val54));
      buf0[7] = (buf0[7]+(alu32*val21)+(alu37*val22)+(alu59*val23)+(alu43*val24)+(alu46*val25)+(alu65*val26)+(alu53*val27)+(alu56*val28)+(alu71*val29));
      buf0[8] = (buf0[8]+(alu37*val55)+(alu59*val20)+(alu62*val30)+(alu46*val31)+(alu65*val32)+(alu68*val42)+(alu56*val43)+(alu71*val44)+(alu74*val45));
      buf0[9] = (buf0[9]+(alu37*val33)+(alu59*val34)+(alu62*val35)+(alu46*val36)+(alu65*val37)+(alu68*val38)+(alu56*val39)+(alu71*val40)+(alu74*val41));
    }
  }
  var alu102 = (alu0+cast1+bitcast<i32>((bitcast<u32>(gidx2)<<20u)));
  data0_4194304[alu102] = buf0[0];
  data0_4194304[(alu102+1)] = buf0[4];
  data0_4194304[(alu102+2)] = buf0[8];
  data0_4194304[(alu102+262144)] = buf0[1];
  data0_4194304[(alu102+262145)] = buf0[5];
  data0_4194304[(alu102+262146)] = buf0[9];
  data0_4194304[(alu102+262147)] = buf0[13];
  data0_4194304[(alu102+3)] = buf0[12];
  data0_4194304[(alu102+524288)] = buf0[2];
  data0_4194304[(alu102+524289)] = buf0[6];
  data0_4194304[(alu102+524290)] = buf0[10];
  data0_4194304[(alu102+524291)] = buf0[14];
  data0_4194304[(alu102+786432)] = buf0[3];
  data0_4194304[(alu102+786433)] = buf0[7];
  data0_4194304[(alu102+786434)] = buf0[11];
  data0_4194304[(alu102+786435)] = buf0[15];
}`;

const E_4096_8_16_2_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_2097152:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_2097152:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+bitcast<i32>((bitcast<u32>(lidx0)<<18u)));
  var val0 = data1_4194304[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_4194304[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_4194304[alu2];
  var alu3 = (alu0+2097152);
  var val3 = data1_4194304[alu3];
  var alu4 = (alu0+2097153);
  var val4 = data1_4194304[alu4];
  var alu5 = (alu0+2097154);
  var val5 = data1_4194304[alu5];
  var alu6 = (alu0+2097155);
  var val6 = data1_4194304[alu6];
  var alu7 = (alu0+3);
  var val7 = data1_4194304[alu7];
  var val8 = data2_16[lidx0];
  var alu8 = (lidx0+8);
  var val9 = data2_16[alu8];
  var val10 = data3_16[lidx0];
  var val11 = data3_16[alu8];
  var val12 = data4_2097152[alu0];
  var val13 = data4_2097152[alu1];
  var val14 = data4_2097152[alu2];
  var val15 = data4_2097152[alu7];
  var val16 = data5_2097152[alu0];
  var val17 = data5_2097152[alu1];
  var val18 = data5_2097152[alu2];
  var val19 = data5_2097152[alu7];
  var alu9 = (1/val10);
  var alu10 = (1/val11);
  var alu11 = (((val0-val8)*alu9)+val12);
  var alu12 = (((val1-val8)*alu9)+val13);
  var alu13 = (((val2-val8)*alu9)+val14);
  var alu14 = (((val3-val9)*alu10)+val16);
  var alu15 = (((val4-val9)*alu10)+val17);
  var alu16 = (((val5-val9)*alu10)+val18);
  var alu17 = (((val6-val9)*alu10)+val19);
  var alu18 = (((val7-val8)*alu9)+val15);
  var alu19 = select(0.0f,alu11,(0.0f<alu11));
  var alu20 = select(0.0f,alu12,(0.0f<alu12));
  var alu21 = select(0.0f,alu13,(0.0f<alu13));
  var alu22 = select(0.0f,alu14,(0.0f<alu14));
  var alu23 = select(0.0f,alu15,(0.0f<alu15));
  var alu24 = select(0.0f,alu16,(0.0f<alu16));
  var alu25 = select(0.0f,alu17,(0.0f<alu17));
  var alu26 = select(0.0f,alu18,(0.0f<alu18));
  data0_4194304[alu0] = alu19;
  data0_4194304[alu1] = alu20;
  data0_4194304[alu2] = alu21;
  data0_4194304[alu3] = alu22;
  data0_4194304[alu4] = alu23;
  data0_4194304[alu5] = alu24;
  data0_4194304[alu6] = alu25;
  data0_4194304[alu7] = alu26;
}`;

const r_4_64_8_8_16_4_4_16_3_3_3_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_6912:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var gidx2 = i32(gindex.z); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<12u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<15);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<3u))+lidx0)<63);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu21 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<12u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<18u)));
      var alu22 = (gidx1+Lidx1);
      var alu23 = ((0<alu22)&(alu22<65));
      var val0 = select(0.0f, data1_4194304[(alu21+i32(-4028))], (alu1&alu4&alu23));
      var alu24 = (alu4&alu23);
      var val1 = select(0.0f, data1_4194304[(alu21+i32(-4029))], alu24);
      var val2 = select(0.0f, data1_4194304[(alu21+i32(-4030))], alu24);
      var val3 = select(0.0f, data1_4194304[(alu21+i32(-4031))], alu24);
      var val4 = select(0.0f, data1_4194304[(alu21+i32(-4032))], alu24);
      var val5 = select(0.0f, data1_4194304[(alu21+i32(-4033))], (alu2&alu4&alu23));
      var val6 = select(0.0f, data1_4194304[(alu21+i32(-4092))], (alu1&alu23));
      var val7 = select(0.0f, data1_4194304[(alu21+i32(-4093))], alu23);
      var val8 = select(0.0f, data1_4194304[(alu21+i32(-4094))], alu23);
      var val9 = select(0.0f, data1_4194304[(alu21+i32(-4095))], alu23);
      var val10 = select(0.0f, data1_4194304[(alu21+i32(-4096))], alu23);
      var val11 = select(0.0f, data1_4194304[(alu21+i32(-4097))], (alu2&alu23));
      var val12 = select(0.0f, data1_4194304[(alu21+i32(-4156))], (alu1&alu3&alu23));
      var alu25 = (alu3&alu23);
      var val13 = select(0.0f, data1_4194304[(alu21+i32(-4157))], alu25);
      var val14 = select(0.0f, data1_4194304[(alu21+i32(-4158))], alu25);
      var val15 = select(0.0f, data1_4194304[(alu21+i32(-4159))], alu25);
      var val16 = select(0.0f, data1_4194304[(alu21+i32(-4160))], alu25);
      var val17 = select(0.0f, data1_4194304[(alu21+i32(-4161))], (alu2&alu3&alu23));
      var alu26 = ((Lidx0*27)+(Lidx1*9)+(gidx2*1728));
      var val18 = data2_6912[(alu26+1)];
      var val19 = data2_6912[(alu26+1296)];
      var val20 = data2_6912[(alu26+1297)];
      var val21 = data2_6912[(alu26+1298)];
      var val22 = data2_6912[(alu26+1299)];
      var val23 = data2_6912[(alu26+1300)];
      var val24 = data2_6912[(alu26+1301)];
      var val25 = data2_6912[(alu26+1302)];
      var val26 = data2_6912[(alu26+1303)];
      var val27 = data2_6912[(alu26+1304)];
      var val28 = data2_6912[(alu26+2)];
      var val29 = data2_6912[(alu26+3)];
      var val30 = data2_6912[(alu26+4)];
      var val31 = data2_6912[(alu26+432)];
      var val32 = data2_6912[(alu26+433)];
      var val33 = data2_6912[(alu26+434)];
      var val34 = data2_6912[(alu26+435)];
      var val35 = data2_6912[(alu26+436)];
      var val36 = data2_6912[(alu26+437)];
      var val37 = data2_6912[(alu26+438)];
      var val38 = data2_6912[(alu26+439)];
      var val39 = data2_6912[(alu26+440)];
      var val40 = data2_6912[(alu26+5)];
      var val41 = data2_6912[(alu26+6)];
      var val42 = data2_6912[(alu26+7)];
      var val43 = data2_6912[(alu26+8)];
      var val44 = data2_6912[(alu26+864)];
      var val45 = data2_6912[(alu26+865)];
      var val46 = data2_6912[(alu26+866)];
      var val47 = data2_6912[(alu26+867)];
      var val48 = data2_6912[(alu26+868)];
      var val49 = data2_6912[(alu26+869)];
      var val50 = data2_6912[(alu26+870)];
      var val51 = data2_6912[(alu26+871)];
      var val52 = data2_6912[(alu26+872)];
      var val53 = data2_6912[alu26];
      buf0[0] = (buf0[0]+(val17*val53)+(val16*val18)+(val15*val28)+(val11*val29)+(val10*val30)+(val9*val40)+(val5*val41)+(val4*val42)+(val3*val43));
      buf0[1] = (buf0[1]+(val17*val31)+(val16*val32)+(val15*val33)+(val11*val34)+(val10*val35)+(val9*val36)+(val5*val37)+(val4*val38)+(val3*val39));
      buf0[10] = (buf0[10]+(val15*val44)+(val14*val45)+(val13*val46)+(val9*val47)+(val8*val48)+(val7*val49)+(val3*val50)+(val2*val51)+(val1*val52));
      buf0[11] = (buf0[11]+(val15*val19)+(val14*val20)+(val13*val21)+(val9*val22)+(val8*val23)+(val7*val24)+(val3*val25)+(val2*val26)+(val1*val27));
      buf0[12] = (buf0[12]+(val14*val53)+(val13*val18)+(val12*val28)+(val8*val29)+(val7*val30)+(val6*val40)+(val2*val41)+(val1*val42)+(val0*val43));
      buf0[13] = (buf0[13]+(val14*val31)+(val13*val32)+(val12*val33)+(val8*val34)+(val7*val35)+(val6*val36)+(val2*val37)+(val1*val38)+(val0*val39));
      buf0[14] = (buf0[14]+(val14*val44)+(val13*val45)+(val12*val46)+(val8*val47)+(val7*val48)+(val6*val49)+(val2*val50)+(val1*val51)+(val0*val52));
      buf0[15] = (buf0[15]+(val14*val19)+(val13*val20)+(val12*val21)+(val8*val22)+(val7*val23)+(val6*val24)+(val2*val25)+(val1*val26)+(val0*val27));
      buf0[2] = (buf0[2]+(val17*val44)+(val16*val45)+(val15*val46)+(val11*val47)+(val10*val48)+(val9*val49)+(val5*val50)+(val4*val51)+(val3*val52));
      buf0[3] = (buf0[3]+(val17*val19)+(val16*val20)+(val15*val21)+(val11*val22)+(val10*val23)+(val9*val24)+(val5*val25)+(val4*val26)+(val3*val27));
      buf0[4] = (buf0[4]+(val16*val53)+(val15*val18)+(val14*val28)+(val10*val29)+(val9*val30)+(val8*val40)+(val4*val41)+(val3*val42)+(val2*val43));
      buf0[5] = (buf0[5]+(val16*val31)+(val15*val32)+(val14*val33)+(val10*val34)+(val9*val35)+(val8*val36)+(val4*val37)+(val3*val38)+(val2*val39));
      buf0[6] = (buf0[6]+(val16*val44)+(val15*val45)+(val14*val46)+(val10*val47)+(val9*val48)+(val8*val49)+(val4*val50)+(val3*val51)+(val2*val52));
      buf0[7] = (buf0[7]+(val16*val19)+(val15*val20)+(val14*val21)+(val10*val22)+(val9*val23)+(val8*val24)+(val4*val25)+(val3*val26)+(val2*val27));
      buf0[8] = (buf0[8]+(val15*val53)+(val14*val18)+(val13*val28)+(val9*val29)+(val8*val30)+(val7*val40)+(val3*val41)+(val2*val42)+(val1*val43));
      buf0[9] = (buf0[9]+(val15*val31)+(val14*val32)+(val13*val33)+(val9*val34)+(val8*val35)+(val7*val36)+(val3*val37)+(val2*val38)+(val1*val39));
    }
  }
  var alu45 = (alu0+cast1+bitcast<i32>((bitcast<u32>(gidx2)<<20u)));
  data0_4194304[alu45] = buf0[0];
  data0_4194304[(alu45+1)] = buf0[4];
  data0_4194304[(alu45+2)] = buf0[8];
  data0_4194304[(alu45+262144)] = buf0[1];
  data0_4194304[(alu45+262145)] = buf0[5];
  data0_4194304[(alu45+262146)] = buf0[9];
  data0_4194304[(alu45+262147)] = buf0[13];
  data0_4194304[(alu45+3)] = buf0[12];
  data0_4194304[(alu45+524288)] = buf0[2];
  data0_4194304[(alu45+524289)] = buf0[6];
  data0_4194304[(alu45+524290)] = buf0[10];
  data0_4194304[(alu45+524291)] = buf0[14];
  data0_4194304[(alu45+786432)] = buf0[3];
  data0_4194304[(alu45+786433)] = buf0[7];
  data0_4194304[(alu45+786434)] = buf0[11];
  data0_4194304[(alu45+786435)] = buf0[15];
}`;

const E_2_4096_8_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_4194304:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var gidx1 = i32(gindex.y); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<21u))+bitcast<i32>((bitcast<u32>(lidx0)<<18u))));
  var val0 = data1_4194304[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_4194304[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_4194304[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_4194304[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_16[alu4];
  var val5 = data3_16[alu4];
  var val6 = data4_4194304[alu0];
  var val7 = data4_4194304[alu1];
  var val8 = data4_4194304[alu2];
  var val9 = data4_4194304[alu3];
  var alu5 = (1/val5);
  var alu6 = (((val0-val4)*alu5)+val6);
  var alu7 = (((val1-val4)*alu5)+val7);
  var alu8 = (((val2-val4)*alu5)+val8);
  var alu9 = (((val3-val4)*alu5)+val9);
  var alu10 = select(0.0f,alu6,(0.0f<alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  data0_4194304[alu0] = alu10;
  data0_4194304[alu1] = alu11;
  data0_4194304[alu2] = alu12;
  data0_4194304[alu3] = alu13;
}`;

const r_8_32_2_16_8_4_4_16_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_13824:array<f32>;
@compute @workgroup_size(16,8) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 2 */
  var gidx1 = i32(gindex.y); /* 32 */
  var gidx2 = i32(gindex.z); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  var lidx1 = i32(lindex.y); /* 8 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(gidx1);
  var cast2 = bitcast<u32>(lidx0);
  var cast3 = bitcast<u32>(lidx1);
  var cast4 = bitcast<i32>((cast3<<3u));
  var alu0 = ((((lidx0+15)>>4u)+gidx0+1)>>1u);
  var alu1 = (0<lidx1);
  var alu2 = (0<(gidx0+lidx0));
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu19 = (bitcast<i32>((bitcast<u32>(((bitcast<i32>((cast0<<4u))+lidx0+31)&31))<<7u))+cast4+bitcast<i32>((bitcast<u32>(((bitcast<i32>((cast1<<1u))+Lidx1+alu0+62)&63))<<12u))+bitcast<i32>((bitcast<u32>(((((((alu0+Lidx1)>>1u)+gidx1+31)>>5u)+Lidx0+15)&15))<<18u)));
      var alu20 = (0<(gidx1+Lidx1));
      var val0 = select(0.0f, data1_4194304[(alu19+63)], (alu1&alu2&alu20));
      var alu21 = (alu2&alu20);
      var val1 = select(0.0f, data1_4194304[(alu19+64)], alu21);
      var val2 = select(0.0f, data1_4194304[(alu19+65)], alu21);
      var val3 = select(0.0f, data1_4194304[(alu19+66)], alu21);
      var val4 = select(0.0f, data1_4194304[(alu19+67)], alu21);
      var val5 = select(0.0f, data1_4194304[(alu19+68)], alu21);
      var val6 = select(0.0f, data1_4194304[(alu19+69)], alu21);
      var val7 = select(0.0f, data1_4194304[(alu19+70)], alu21);
      var val8 = select(0.0f, data1_4194304[(alu19+71)], alu21);
      var alu22 = (bitcast<i32>((cast0<<11u))+bitcast<i32>((cast2<<7u))+cast4+(bitcast<i32>((cast1<<13u))+bitcast<i32>((bitcast<u32>(Lidx1)<<12u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<18u)));
      var val9 = select(0.0f, data1_4194304[(alu22+i32(-4025))], alu20);
      var val10 = select(0.0f, data1_4194304[(alu22+i32(-4026))], alu20);
      var val11 = select(0.0f, data1_4194304[(alu22+i32(-4027))], alu20);
      var val12 = select(0.0f, data1_4194304[(alu22+i32(-4028))], alu20);
      var val13 = select(0.0f, data1_4194304[(alu22+i32(-4029))], alu20);
      var val14 = select(0.0f, data1_4194304[(alu22+i32(-4030))], alu20);
      var val15 = select(0.0f, data1_4194304[(alu22+i32(-4031))], alu20);
      var val16 = select(0.0f, data1_4194304[(alu22+i32(-4032))], alu20);
      var alu23 = (alu1&alu20);
      var val17 = select(0.0f, data1_4194304[(alu22+i32(-4033))], alu23);
      var val18 = select(0.0f, data1_4194304[(alu22+i32(-4089))], alu20);
      var val19 = select(0.0f, data1_4194304[(alu22+i32(-4090))], alu20);
      var val20 = select(0.0f, data1_4194304[(alu22+i32(-4091))], alu20);
      var val21 = select(0.0f, data1_4194304[(alu22+i32(-4092))], alu20);
      var val22 = select(0.0f, data1_4194304[(alu22+i32(-4093))], alu20);
      var val23 = select(0.0f, data1_4194304[(alu22+i32(-4094))], alu20);
      var val24 = select(0.0f, data1_4194304[(alu22+i32(-4095))], alu20);
      var val25 = select(0.0f, data1_4194304[(alu22+i32(-4096))], alu20);
      var val26 = select(0.0f, data1_4194304[(alu22+i32(-4097))], alu23);
      var alu24 = ((Lidx0*27)+(Lidx1*9)+(gidx2*1728));
      var val27 = data2_13824[(alu24+1)];
      var val28 = data2_13824[(alu24+1296)];
      var val29 = data2_13824[(alu24+1297)];
      var val30 = data2_13824[(alu24+1298)];
      var val31 = data2_13824[(alu24+1299)];
      var val32 = data2_13824[(alu24+1300)];
      var val33 = data2_13824[(alu24+1301)];
      var val34 = data2_13824[(alu24+1302)];
      var val35 = data2_13824[(alu24+1303)];
      var val36 = data2_13824[(alu24+1304)];
      var val37 = data2_13824[(alu24+2)];
      var val38 = data2_13824[(alu24+3)];
      var val39 = data2_13824[(alu24+4)];
      var val40 = data2_13824[(alu24+432)];
      var val41 = data2_13824[(alu24+433)];
      var val42 = data2_13824[(alu24+434)];
      var val43 = data2_13824[(alu24+435)];
      var val44 = data2_13824[(alu24+436)];
      var val45 = data2_13824[(alu24+437)];
      var val46 = data2_13824[(alu24+438)];
      var val47 = data2_13824[(alu24+439)];
      var val48 = data2_13824[(alu24+440)];
      var val49 = data2_13824[(alu24+5)];
      var val50 = data2_13824[(alu24+6)];
      var val51 = data2_13824[(alu24+7)];
      var val52 = data2_13824[(alu24+8)];
      var val53 = data2_13824[(alu24+864)];
      var val54 = data2_13824[(alu24+865)];
      var val55 = data2_13824[(alu24+866)];
      var val56 = data2_13824[(alu24+867)];
      var val57 = data2_13824[(alu24+868)];
      var val58 = data2_13824[(alu24+869)];
      var val59 = data2_13824[(alu24+870)];
      var val60 = data2_13824[(alu24+871)];
      var val61 = data2_13824[(alu24+872)];
      var val62 = data2_13824[alu24];
      buf0[0] = (buf0[0]+(val0*val62)+(val1*val27)+(val2*val37)+(val26*val38)+(val25*val39)+(val24*val49)+(val17*val50)+(val16*val51)+(val15*val52));
      buf0[1] = (buf0[1]+(val0*val40)+(val1*val41)+(val2*val42)+(val26*val43)+(val25*val44)+(val24*val45)+(val17*val46)+(val16*val47)+(val15*val48));
      buf0[10] = (buf0[10]+(val4*val53)+(val5*val54)+(val6*val55)+(val22*val56)+(val21*val57)+(val20*val58)+(val13*val59)+(val12*val60)+(val11*val61));
      buf0[11] = (buf0[11]+(val4*val28)+(val5*val29)+(val6*val30)+(val22*val31)+(val21*val32)+(val20*val33)+(val13*val34)+(val12*val35)+(val11*val36));
      buf0[12] = (buf0[12]+(val6*val62)+(val7*val27)+(val8*val37)+(val20*val38)+(val19*val39)+(val18*val49)+(val11*val50)+(val10*val51)+(val9*val52));
      buf0[13] = (buf0[13]+(val6*val40)+(val7*val41)+(val8*val42)+(val20*val43)+(val19*val44)+(val18*val45)+(val11*val46)+(val10*val47)+(val9*val48));
      buf0[14] = (buf0[14]+(val6*val53)+(val7*val54)+(val8*val55)+(val20*val56)+(val19*val57)+(val18*val58)+(val11*val59)+(val10*val60)+(val9*val61));
      buf0[15] = (buf0[15]+(val6*val28)+(val7*val29)+(val8*val30)+(val20*val31)+(val19*val32)+(val18*val33)+(val11*val34)+(val10*val35)+(val9*val36));
      buf0[2] = (buf0[2]+(val0*val53)+(val1*val54)+(val2*val55)+(val26*val56)+(val25*val57)+(val24*val58)+(val17*val59)+(val16*val60)+(val15*val61));
      buf0[3] = (buf0[3]+(val0*val28)+(val1*val29)+(val2*val30)+(val26*val31)+(val25*val32)+(val24*val33)+(val17*val34)+(val16*val35)+(val15*val36));
      buf0[4] = (buf0[4]+(val2*val62)+(val3*val27)+(val4*val37)+(val24*val38)+(val23*val39)+(val22*val49)+(val15*val50)+(val14*val51)+(val13*val52));
      buf0[5] = (buf0[5]+(val2*val40)+(val3*val41)+(val4*val42)+(val24*val43)+(val23*val44)+(val22*val45)+(val15*val46)+(val14*val47)+(val13*val48));
      buf0[6] = (buf0[6]+(val2*val53)+(val3*val54)+(val4*val55)+(val24*val56)+(val23*val57)+(val22*val58)+(val15*val59)+(val14*val60)+(val13*val61));
      buf0[7] = (buf0[7]+(val2*val28)+(val3*val29)+(val4*val30)+(val24*val31)+(val23*val32)+(val22*val33)+(val15*val34)+(val14*val35)+(val13*val36));
      buf0[8] = (buf0[8]+(val4*val62)+(val5*val27)+(val6*val37)+(val22*val38)+(val21*val39)+(val20*val49)+(val13*val50)+(val12*val51)+(val11*val52));
      buf0[9] = (buf0[9]+(val4*val40)+(val5*val41)+(val6*val42)+(val22*val43)+(val21*val44)+(val20*val45)+(val13*val46)+(val12*val47)+(val11*val48));
    }
  }
  var alu43 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast2<<5u))+bitcast<i32>((cast3<<2u))+bitcast<i32>((cast1<<10u))+bitcast<i32>((bitcast<u32>(gidx2)<<17u)));
  data0_1048576[alu43] = buf0[0];
  data0_1048576[(alu43+1)] = buf0[4];
  data0_1048576[(alu43+2)] = buf0[8];
  data0_1048576[(alu43+3)] = buf0[12];
  data0_1048576[(alu43+32768)] = buf0[1];
  data0_1048576[(alu43+32769)] = buf0[5];
  data0_1048576[(alu43+32770)] = buf0[9];
  data0_1048576[(alu43+32771)] = buf0[13];
  data0_1048576[(alu43+65536)] = buf0[2];
  data0_1048576[(alu43+65537)] = buf0[6];
  data0_1048576[(alu43+65538)] = buf0[10];
  data0_1048576[(alu43+65539)] = buf0[14];
  data0_1048576[(alu43+98304)] = buf0[3];
  data0_1048576[(alu43+98305)] = buf0[7];
  data0_1048576[(alu43+98306)] = buf0[11];
  data0_1048576[(alu43+98307)] = buf0[15];
}`;

const r_8_32_2_16_8_4_4_16 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_512:array<f32>;
@compute @workgroup_size(16,8) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 2 */
  var gidx1 = i32(gindex.y); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  var lidx1 = i32(lindex.y); /* 8 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(gidx1);
  var cast2 = bitcast<u32>(lidx0);
  var cast3 = bitcast<u32>(lidx1);
  var alu0 = (bitcast<i32>((cast0<<11u))+bitcast<i32>((cast2<<7u))+bitcast<i32>((cast3<<3u))+bitcast<i32>((cast1<<13u)));
  var val0 = data1_4194304[alu0];
  var val1 = data1_4194304[(alu0+1048576)];
  var val2 = data1_4194304[(alu0+1048578)];
  var val3 = data1_4194304[(alu0+1048580)];
  var val4 = data1_4194304[(alu0+1048582)];
  var val5 = data1_4194304[(alu0+1310720)];
  var val6 = data1_4194304[(alu0+1310722)];
  var val7 = data1_4194304[(alu0+1310724)];
  var val8 = data1_4194304[(alu0+1310726)];
  var val9 = data1_4194304[(alu0+1572864)];
  var val10 = data1_4194304[(alu0+1572866)];
  var val11 = data1_4194304[(alu0+1572868)];
  var val12 = data1_4194304[(alu0+1572870)];
  var val13 = data1_4194304[(alu0+1835008)];
  var val14 = data1_4194304[(alu0+1835010)];
  var val15 = data1_4194304[(alu0+1835012)];
  var val16 = data1_4194304[(alu0+1835014)];
  var val17 = data1_4194304[(alu0+2)];
  var val18 = data1_4194304[(alu0+2097152)];
  var val19 = data1_4194304[(alu0+2097154)];
  var val20 = data1_4194304[(alu0+2097156)];
  var val21 = data1_4194304[(alu0+2097158)];
  var val22 = data1_4194304[(alu0+2359296)];
  var val23 = data1_4194304[(alu0+2359298)];
  var val24 = data1_4194304[(alu0+2359300)];
  var val25 = data1_4194304[(alu0+2359302)];
  var val26 = data1_4194304[(alu0+262144)];
  var val27 = data1_4194304[(alu0+2621440)];
  var val28 = data1_4194304[(alu0+2621442)];
  var val29 = data1_4194304[(alu0+2621444)];
  var val30 = data1_4194304[(alu0+2621446)];
  var val31 = data1_4194304[(alu0+262146)];
  var val32 = data1_4194304[(alu0+262148)];
  var val33 = data1_4194304[(alu0+262150)];
  var val34 = data1_4194304[(alu0+2883584)];
  var val35 = data1_4194304[(alu0+2883586)];
  var val36 = data1_4194304[(alu0+2883588)];
  var val37 = data1_4194304[(alu0+2883590)];
  var val38 = data1_4194304[(alu0+3145728)];
  var val39 = data1_4194304[(alu0+3145730)];
  var val40 = data1_4194304[(alu0+3145732)];
  var val41 = data1_4194304[(alu0+3145734)];
  var val42 = data1_4194304[(alu0+3407872)];
  var val43 = data1_4194304[(alu0+3407874)];
  var val44 = data1_4194304[(alu0+3407876)];
  var val45 = data1_4194304[(alu0+3407878)];
  var val46 = data1_4194304[(alu0+3670016)];
  var val47 = data1_4194304[(alu0+3670018)];
  var val48 = data1_4194304[(alu0+3670020)];
  var val49 = data1_4194304[(alu0+3670022)];
  var val50 = data1_4194304[(alu0+3932160)];
  var val51 = data1_4194304[(alu0+3932162)];
  var val52 = data1_4194304[(alu0+3932164)];
  var val53 = data1_4194304[(alu0+3932166)];
  var val54 = data1_4194304[(alu0+4)];
  var val55 = data1_4194304[(alu0+524288)];
  var val56 = data1_4194304[(alu0+524290)];
  var val57 = data1_4194304[(alu0+524292)];
  var val58 = data1_4194304[(alu0+524294)];
  var val59 = data1_4194304[(alu0+6)];
  var val60 = data1_4194304[(alu0+786432)];
  var val61 = data1_4194304[(alu0+786434)];
  var val62 = data1_4194304[(alu0+786436)];
  var val63 = data1_4194304[(alu0+786438)];
  var gidx2 = i32(gindex.z); /* 8 */
  var cast4 = bitcast<u32>(gidx2);
  var cast5 = bitcast<i32>((cast4<<6u));
  var val64 = data2_512[cast5];
  var val65 = data2_512[(cast5+1)];
  var val66 = data2_512[(cast5+10)];
  var val67 = data2_512[(cast5+11)];
  var val68 = data2_512[(cast5+12)];
  var val69 = data2_512[(cast5+13)];
  var val70 = data2_512[(cast5+14)];
  var val71 = data2_512[(cast5+15)];
  var val72 = data2_512[(cast5+16)];
  var val73 = data2_512[(cast5+17)];
  var val74 = data2_512[(cast5+18)];
  var val75 = data2_512[(cast5+19)];
  var val76 = data2_512[(cast5+2)];
  var val77 = data2_512[(cast5+20)];
  var val78 = data2_512[(cast5+21)];
  var val79 = data2_512[(cast5+22)];
  var val80 = data2_512[(cast5+23)];
  var val81 = data2_512[(cast5+24)];
  var val82 = data2_512[(cast5+25)];
  var val83 = data2_512[(cast5+26)];
  var val84 = data2_512[(cast5+27)];
  var val85 = data2_512[(cast5+28)];
  var val86 = data2_512[(cast5+29)];
  var val87 = data2_512[(cast5+3)];
  var val88 = data2_512[(cast5+30)];
  var val89 = data2_512[(cast5+31)];
  var val90 = data2_512[(cast5+32)];
  var val91 = data2_512[(cast5+33)];
  var val92 = data2_512[(cast5+34)];
  var val93 = data2_512[(cast5+35)];
  var val94 = data2_512[(cast5+36)];
  var val95 = data2_512[(cast5+37)];
  var val96 = data2_512[(cast5+38)];
  var val97 = data2_512[(cast5+39)];
  var val98 = data2_512[(cast5+4)];
  var val99 = data2_512[(cast5+40)];
  var val100 = data2_512[(cast5+41)];
  var val101 = data2_512[(cast5+42)];
  var val102 = data2_512[(cast5+43)];
  var val103 = data2_512[(cast5+44)];
  var val104 = data2_512[(cast5+45)];
  var val105 = data2_512[(cast5+46)];
  var val106 = data2_512[(cast5+47)];
  var val107 = data2_512[(cast5+48)];
  var val108 = data2_512[(cast5+49)];
  var val109 = data2_512[(cast5+5)];
  var val110 = data2_512[(cast5+50)];
  var val111 = data2_512[(cast5+51)];
  var val112 = data2_512[(cast5+52)];
  var val113 = data2_512[(cast5+53)];
  var val114 = data2_512[(cast5+54)];
  var val115 = data2_512[(cast5+55)];
  var val116 = data2_512[(cast5+56)];
  var val117 = data2_512[(cast5+57)];
  var val118 = data2_512[(cast5+58)];
  var val119 = data2_512[(cast5+59)];
  var val120 = data2_512[(cast5+6)];
  var val121 = data2_512[(cast5+60)];
  var val122 = data2_512[(cast5+61)];
  var val123 = data2_512[(cast5+62)];
  var val124 = data2_512[(cast5+63)];
  var val125 = data2_512[(cast5+7)];
  var val126 = data2_512[(cast5+8)];
  var val127 = data2_512[(cast5+9)];
  var alu1 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast2<<5u))+bitcast<i32>((cast3<<2u))+bitcast<i32>((cast1<<10u))+bitcast<i32>((cast4<<17u)));
  data0_1048576[alu1] = ((val0*val64)+(val26*val65)+(val55*val76)+(val60*val87)+(val1*val98)+(val5*val109)+(val9*val120)+(val13*val125)+(val18*val126)+(val22*val127)+(val27*val66)+(val34*val67)+(val38*val68)+(val42*val69)+(val46*val70)+(val50*val71));
  data0_1048576[(alu1+1)] = ((val17*val64)+(val31*val65)+(val56*val76)+(val61*val87)+(val2*val98)+(val6*val109)+(val10*val120)+(val14*val125)+(val19*val126)+(val23*val127)+(val28*val66)+(val35*val67)+(val39*val68)+(val43*val69)+(val47*val70)+(val51*val71));
  data0_1048576[(alu1+2)] = ((val54*val64)+(val32*val65)+(val57*val76)+(val62*val87)+(val3*val98)+(val7*val109)+(val11*val120)+(val15*val125)+(val20*val126)+(val24*val127)+(val29*val66)+(val36*val67)+(val40*val68)+(val44*val69)+(val48*val70)+(val52*val71));
  data0_1048576[(alu1+3)] = ((val59*val64)+(val33*val65)+(val58*val76)+(val63*val87)+(val4*val98)+(val8*val109)+(val12*val120)+(val16*val125)+(val21*val126)+(val25*val127)+(val30*val66)+(val37*val67)+(val41*val68)+(val45*val69)+(val49*val70)+(val53*val71));
  data0_1048576[(alu1+32768)] = ((val0*val72)+(val26*val73)+(val55*val74)+(val60*val75)+(val1*val77)+(val5*val78)+(val9*val79)+(val13*val80)+(val18*val81)+(val22*val82)+(val27*val83)+(val34*val84)+(val38*val85)+(val42*val86)+(val46*val88)+(val50*val89));
  data0_1048576[(alu1+32769)] = ((val17*val72)+(val31*val73)+(val56*val74)+(val61*val75)+(val2*val77)+(val6*val78)+(val10*val79)+(val14*val80)+(val19*val81)+(val23*val82)+(val28*val83)+(val35*val84)+(val39*val85)+(val43*val86)+(val47*val88)+(val51*val89));
  data0_1048576[(alu1+32770)] = ((val54*val72)+(val32*val73)+(val57*val74)+(val62*val75)+(val3*val77)+(val7*val78)+(val11*val79)+(val15*val80)+(val20*val81)+(val24*val82)+(val29*val83)+(val36*val84)+(val40*val85)+(val44*val86)+(val48*val88)+(val52*val89));
  data0_1048576[(alu1+32771)] = ((val59*val72)+(val33*val73)+(val58*val74)+(val63*val75)+(val4*val77)+(val8*val78)+(val12*val79)+(val16*val80)+(val21*val81)+(val25*val82)+(val30*val83)+(val37*val84)+(val41*val85)+(val45*val86)+(val49*val88)+(val53*val89));
  data0_1048576[(alu1+65536)] = ((val0*val90)+(val26*val91)+(val55*val92)+(val60*val93)+(val1*val94)+(val5*val95)+(val9*val96)+(val13*val97)+(val18*val99)+(val22*val100)+(val27*val101)+(val34*val102)+(val38*val103)+(val42*val104)+(val46*val105)+(val50*val106));
  data0_1048576[(alu1+65537)] = ((val17*val90)+(val31*val91)+(val56*val92)+(val61*val93)+(val2*val94)+(val6*val95)+(val10*val96)+(val14*val97)+(val19*val99)+(val23*val100)+(val28*val101)+(val35*val102)+(val39*val103)+(val43*val104)+(val47*val105)+(val51*val106));
  data0_1048576[(alu1+65538)] = ((val54*val90)+(val32*val91)+(val57*val92)+(val62*val93)+(val3*val94)+(val7*val95)+(val11*val96)+(val15*val97)+(val20*val99)+(val24*val100)+(val29*val101)+(val36*val102)+(val40*val103)+(val44*val104)+(val48*val105)+(val52*val106));
  data0_1048576[(alu1+65539)] = ((val59*val90)+(val33*val91)+(val58*val92)+(val63*val93)+(val4*val94)+(val8*val95)+(val12*val96)+(val16*val97)+(val21*val99)+(val25*val100)+(val30*val101)+(val37*val102)+(val41*val103)+(val45*val104)+(val49*val105)+(val53*val106));
  data0_1048576[(alu1+98304)] = ((val0*val107)+(val26*val108)+(val55*val110)+(val60*val111)+(val1*val112)+(val5*val113)+(val9*val114)+(val13*val115)+(val18*val116)+(val22*val117)+(val27*val118)+(val34*val119)+(val38*val121)+(val42*val122)+(val46*val123)+(val50*val124));
  data0_1048576[(alu1+98305)] = ((val17*val107)+(val31*val108)+(val56*val110)+(val61*val111)+(val2*val112)+(val6*val113)+(val10*val114)+(val14*val115)+(val19*val116)+(val23*val117)+(val28*val118)+(val35*val119)+(val39*val121)+(val43*val122)+(val47*val123)+(val51*val124));
  data0_1048576[(alu1+98306)] = ((val54*val107)+(val32*val108)+(val57*val110)+(val62*val111)+(val3*val112)+(val7*val113)+(val11*val114)+(val15*val115)+(val20*val116)+(val24*val117)+(val29*val118)+(val36*val119)+(val40*val121)+(val44*val122)+(val48*val123)+(val52*val124));
  data0_1048576[(alu1+98307)] = ((val59*val107)+(val33*val108)+(val58*val110)+(val63*val111)+(val4*val112)+(val8*val113)+(val12*val114)+(val16*val115)+(val21*val116)+(val25*val117)+(val30*val118)+(val37*val119)+(val41*val121)+(val45*val122)+(val49*val123)+(val53*val124));
}`;

const r_1024_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 1024 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val0 = data1_1048576[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_1024[gidx0] = buf1[0];
  }
}`;

const r_32_16_2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = (buf1[0]*3.0517578125e-05f);
  }
}`;

const r_32_32_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_1024:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 32 */
  var val0 = data2_32[gidx1];
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val1 = data1_1048576[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u))+bitcast<i32>((cast0<<15u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_1024[(bitcast<i32>((cast0<<5u))+gidx0)] = buf1[0];
  }
}`;

const r_32_16_2_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1024:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_1024[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = sqrt(((buf1[0]*3.0517578125e-05f)+9.999999747378752e-06f));
  }
}`;

const r_8_32_2_16_8_4_4_32_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_27648:array<f32>;
@compute @workgroup_size(16,8) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 2 */
  var gidx1 = i32(gindex.y); /* 32 */
  var gidx2 = i32(gindex.z); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  var lidx1 = i32(lindex.y); /* 8 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<10u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<5u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<7);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<4u))+lidx0)<31);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val0 = data2_32[Lidx0];
    var val1 = data3_32[Lidx0];
    var alu21 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<10u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<15u)));
      var alu23 = (gidx1+Lidx1);
      var alu24 = ((0<alu23)&(alu23<33));
      var val2 = select(0.0f, data1_1048576[(alu22+i32(-1020))], (alu1&alu24));
      var val3 = select(0.0f, data1_1048576[(alu22+i32(-1021))], alu24);
      var val4 = select(0.0f, data1_1048576[(alu22+i32(-1022))], alu24);
      var val5 = select(0.0f, data1_1048576[(alu22+i32(-1023))], alu24);
      var val6 = select(0.0f, data1_1048576[(alu22+i32(-1024))], alu24);
      var val7 = select(0.0f, data1_1048576[(alu22+i32(-1025))], (alu2&alu24));
      var val8 = select(0.0f, data1_1048576[(alu22+i32(-1052))], (alu1&alu3&alu24));
      var alu25 = (alu3&alu24);
      var val9 = select(0.0f, data1_1048576[(alu22+i32(-1053))], alu25);
      var val10 = select(0.0f, data1_1048576[(alu22+i32(-1054))], alu25);
      var val11 = select(0.0f, data1_1048576[(alu22+i32(-1055))], alu25);
      var val12 = select(0.0f, data1_1048576[(alu22+i32(-1056))], alu25);
      var val13 = select(0.0f, data1_1048576[(alu22+i32(-1057))], (alu2&alu3&alu24));
      var val14 = select(0.0f, data1_1048576[(alu22+i32(-988))], (alu1&alu4&alu24));
      var alu26 = (alu4&alu24);
      var val15 = select(0.0f, data1_1048576[(alu22+i32(-989))], alu26);
      var val16 = select(0.0f, data1_1048576[(alu22+i32(-990))], alu26);
      var val17 = select(0.0f, data1_1048576[(alu22+i32(-991))], alu26);
      var val18 = select(0.0f, data1_1048576[(alu22+i32(-992))], alu26);
      var val19 = select(0.0f, data1_1048576[(alu22+i32(-993))], (alu2&alu4&alu24));
      var alu27 = ((Lidx0*27)+(Lidx1*9)+(gidx2*3456));
      var val20 = data4_27648[(alu27+1)];
      var val21 = data4_27648[(alu27+1728)];
      var val22 = data4_27648[(alu27+1729)];
      var val23 = data4_27648[(alu27+1730)];
      var val24 = data4_27648[(alu27+1731)];
      var val25 = data4_27648[(alu27+1732)];
      var val26 = data4_27648[(alu27+1733)];
      var val27 = data4_27648[(alu27+1734)];
      var val28 = data4_27648[(alu27+1735)];
      var val29 = data4_27648[(alu27+1736)];
      var val30 = data4_27648[(alu27+2)];
      var val31 = data4_27648[(alu27+2592)];
      var val32 = data4_27648[(alu27+2593)];
      var val33 = data4_27648[(alu27+2594)];
      var val34 = data4_27648[(alu27+2595)];
      var val35 = data4_27648[(alu27+2596)];
      var val36 = data4_27648[(alu27+2597)];
      var val37 = data4_27648[(alu27+2598)];
      var val38 = data4_27648[(alu27+2599)];
      var val39 = data4_27648[(alu27+2600)];
      var val40 = data4_27648[(alu27+3)];
      var val41 = data4_27648[(alu27+4)];
      var val42 = data4_27648[(alu27+5)];
      var val43 = data4_27648[(alu27+6)];
      var val44 = data4_27648[(alu27+7)];
      var val45 = data4_27648[(alu27+8)];
      var val46 = data4_27648[(alu27+864)];
      var val47 = data4_27648[(alu27+865)];
      var val48 = data4_27648[(alu27+866)];
      var val49 = data4_27648[(alu27+867)];
      var val50 = data4_27648[(alu27+868)];
      var val51 = data4_27648[(alu27+869)];
      var val52 = data4_27648[(alu27+870)];
      var val53 = data4_27648[(alu27+871)];
      var val54 = data4_27648[(alu27+872)];
      var val55 = data4_27648[alu27];
      var alu28 = ((val12-val0)*alu21);
      var alu29 = ((val13-val0)*alu21);
      var alu30 = (alu24&alu3);
      var alu31 = select(0.0f,alu28,(0.0f<alu28));
      var alu32 = select(0.0f,alu31,alu30);
      var alu33 = select(0.0f,alu29,(0.0f<alu29));
      var alu34 = select(0.0f,alu33,(alu30&alu2));
      var alu35 = ((val11-val0)*alu21);
      var alu36 = select(0.0f,alu35,(0.0f<alu35));
      var alu37 = select(0.0f,alu36,alu30);
      var alu38 = ((val7-val0)*alu21);
      var alu39 = select(0.0f,alu38,(0.0f<alu38));
      var alu40 = select(0.0f,alu39,(alu24&alu2));
      var alu41 = ((val6-val0)*alu21);
      var alu42 = select(0.0f,alu41,(0.0f<alu41));
      var alu43 = select(0.0f,alu42,alu24);
      var alu44 = ((val5-val0)*alu21);
      var alu45 = select(0.0f,alu44,(0.0f<alu44));
      var alu46 = select(0.0f,alu45,alu24);
      var alu47 = ((val19-val0)*alu21);
      var alu48 = (alu24&alu4);
      var alu49 = select(0.0f,alu47,(0.0f<alu47));
      var alu50 = select(0.0f,alu49,(alu48&alu2));
      var alu51 = ((val18-val0)*alu21);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu48);
      var alu54 = ((val17-val0)*alu21);
      var alu55 = select(0.0f,alu54,(0.0f<alu54));
      var alu56 = select(0.0f,alu55,alu48);
      var alu57 = ((val10-val0)*alu21);
      var alu58 = select(0.0f,alu57,(0.0f<alu57));
      var alu59 = select(0.0f,alu58,alu30);
      var alu60 = ((val9-val0)*alu21);
      var alu61 = select(0.0f,alu60,(0.0f<alu60));
      var alu62 = select(0.0f,alu61,alu30);
      var alu63 = ((val4-val0)*alu21);
      var alu64 = select(0.0f,alu63,(0.0f<alu63));
      var alu65 = select(0.0f,alu64,alu24);
      var alu66 = ((val3-val0)*alu21);
      var alu67 = select(0.0f,alu66,(0.0f<alu66));
      var alu68 = select(0.0f,alu67,alu24);
      var alu69 = ((val16-val0)*alu21);
      var alu70 = select(0.0f,alu69,(0.0f<alu69));
      var alu71 = select(0.0f,alu70,alu48);
      var alu72 = ((val15-val0)*alu21);
      var alu73 = select(0.0f,alu72,(0.0f<alu72));
      var alu74 = select(0.0f,alu73,alu48);
      var alu75 = ((val8-val0)*alu21);
      var alu76 = select(0.0f,alu75,(0.0f<alu75));
      var alu77 = select(0.0f,alu76,(alu30&alu1));
      var alu78 = ((val2-val0)*alu21);
      var alu79 = select(0.0f,alu78,(0.0f<alu78));
      var alu80 = select(0.0f,alu79,(alu24&alu1));
      var alu81 = ((val14-val0)*alu21);
      var alu82 = select(0.0f,alu81,(0.0f<alu81));
      var alu83 = select(0.0f,alu82,(alu48&alu1));
      buf0[0] = (buf0[0]+(alu34*val55)+(alu32*val20)+(alu37*val30)+(alu40*val40)+(alu43*val41)+(alu46*val42)+(alu50*val43)+(alu53*val44)+(alu56*val45));
      buf0[1] = (buf0[1]+(alu34*val46)+(alu32*val47)+(alu37*val48)+(alu40*val49)+(alu43*val50)+(alu46*val51)+(alu50*val52)+(alu53*val53)+(alu56*val54));
      buf0[10] = (buf0[10]+(alu37*val21)+(alu59*val22)+(alu62*val23)+(alu46*val24)+(alu65*val25)+(alu68*val26)+(alu56*val27)+(alu71*val28)+(alu74*val29));
      buf0[11] = (buf0[11]+(alu37*val31)+(alu59*val32)+(alu62*val33)+(alu46*val34)+(alu65*val35)+(alu68*val36)+(alu56*val37)+(alu71*val38)+(alu74*val39));
      buf0[12] = (buf0[12]+(alu59*val55)+(alu62*val20)+(alu77*val30)+(alu65*val40)+(alu68*val41)+(alu80*val42)+(alu71*val43)+(alu74*val44)+(alu83*val45));
      buf0[13] = (buf0[13]+(alu59*val46)+(alu62*val47)+(alu77*val48)+(alu65*val49)+(alu68*val50)+(alu80*val51)+(alu71*val52)+(alu74*val53)+(alu83*val54));
      buf0[14] = (buf0[14]+(alu59*val21)+(alu62*val22)+(alu77*val23)+(alu65*val24)+(alu68*val25)+(alu80*val26)+(alu71*val27)+(alu74*val28)+(alu83*val29));
      buf0[15] = (buf0[15]+(alu59*val31)+(alu62*val32)+(alu77*val33)+(alu65*val34)+(alu68*val35)+(alu80*val36)+(alu71*val37)+(alu74*val38)+(alu83*val39));
      buf0[2] = (buf0[2]+(alu34*val21)+(alu32*val22)+(alu37*val23)+(alu40*val24)+(alu43*val25)+(alu46*val26)+(alu50*val27)+(alu53*val28)+(alu56*val29));
      buf0[3] = (buf0[3]+(alu34*val31)+(alu32*val32)+(alu37*val33)+(alu40*val34)+(alu43*val35)+(alu46*val36)+(alu50*val37)+(alu53*val38)+(alu56*val39));
      buf0[4] = (buf0[4]+(alu32*val55)+(alu37*val20)+(alu59*val30)+(alu43*val40)+(alu46*val41)+(alu65*val42)+(alu53*val43)+(alu56*val44)+(alu71*val45));
      buf0[5] = (buf0[5]+(alu32*val46)+(alu37*val47)+(alu59*val48)+(alu43*val49)+(alu46*val50)+(alu65*val51)+(alu53*val52)+(alu56*val53)+(alu71*val54));
      buf0[6] = (buf0[6]+(alu32*val21)+(alu37*val22)+(alu59*val23)+(alu43*val24)+(alu46*val25)+(alu65*val26)+(alu53*val27)+(alu56*val28)+(alu71*val29));
      buf0[7] = (buf0[7]+(alu32*val31)+(alu37*val32)+(alu59*val33)+(alu43*val34)+(alu46*val35)+(alu65*val36)+(alu53*val37)+(alu56*val38)+(alu71*val39));
      buf0[8] = (buf0[8]+(alu37*val55)+(alu59*val20)+(alu62*val30)+(alu46*val40)+(alu65*val41)+(alu68*val42)+(alu56*val43)+(alu71*val44)+(alu74*val45));
      buf0[9] = (buf0[9]+(alu37*val46)+(alu59*val47)+(alu62*val48)+(alu46*val49)+(alu65*val50)+(alu68*val51)+(alu56*val52)+(alu71*val53)+(alu74*val54));
    }
  }
  var alu102 = (alu0+cast1+bitcast<i32>((bitcast<u32>(gidx2)<<17u)));
  data0_1048576[alu102] = buf0[0];
  data0_1048576[(alu102+1)] = buf0[4];
  data0_1048576[(alu102+2)] = buf0[8];
  data0_1048576[(alu102+3)] = buf0[12];
  data0_1048576[(alu102+32768)] = buf0[1];
  data0_1048576[(alu102+32769)] = buf0[5];
  data0_1048576[(alu102+32770)] = buf0[9];
  data0_1048576[(alu102+32771)] = buf0[13];
  data0_1048576[(alu102+65536)] = buf0[2];
  data0_1048576[(alu102+65537)] = buf0[6];
  data0_1048576[(alu102+65538)] = buf0[10];
  data0_1048576[(alu102+65539)] = buf0[14];
  data0_1048576[(alu102+98304)] = buf0[3];
  data0_1048576[(alu102+98305)] = buf0[7];
  data0_1048576[(alu102+98306)] = buf0[11];
  data0_1048576[(alu102+98307)] = buf0[15];
}`;

const E_4_512_8_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_1048576:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_32:array<f32>;
@group(0) @binding(7)var<storage,read_write>data6_32:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 512 */
  var gidx1 = i32(gindex.y); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<18u))+bitcast<i32>((bitcast<u32>(lidx0)<<15u))));
  var val0 = data1_1048576[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_1048576[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_1048576[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_1048576[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_32[alu4];
  var val5 = data3_32[alu4];
  var val6 = data4_1048576[alu0];
  var val7 = data4_1048576[alu1];
  var val8 = data4_1048576[alu2];
  var val9 = data4_1048576[alu3];
  var val10 = data5_32[alu4];
  var val11 = data6_32[alu4];
  var alu5 = (1/val5);
  var alu6 = (1/val11);
  var alu7 = (((val0-val4)*alu5)+((val6-val10)*alu6));
  var alu8 = (((val1-val4)*alu5)+((val7-val10)*alu6));
  var alu9 = (((val2-val4)*alu5)+((val8-val10)*alu6));
  var alu10 = (((val3-val4)*alu5)+((val9-val10)*alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  var alu14 = select(0.0f,alu10,(0.0f<alu10));
  data0_1048576[alu0] = alu11;
  data0_1048576[alu1] = alu12;
  data0_1048576[alu2] = alu13;
  data0_1048576[alu3] = alu14;
}`;

const r_8_32_2_16_8_4_4_32_3_3_3_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_27648:array<f32>;
@compute @workgroup_size(16,8) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 2 */
  var gidx1 = i32(gindex.y); /* 32 */
  var gidx2 = i32(gindex.z); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  var lidx1 = i32(lindex.y); /* 8 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<10u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<5u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<7);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<4u))+lidx0)<31);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu21 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<10u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<15u)));
      var alu22 = (gidx1+Lidx1);
      var alu23 = ((0<alu22)&(alu22<33));
      var val0 = select(0.0f, data1_1048576[(alu21+i32(-1020))], (alu1&alu23));
      var val1 = select(0.0f, data1_1048576[(alu21+i32(-1021))], alu23);
      var val2 = select(0.0f, data1_1048576[(alu21+i32(-1022))], alu23);
      var val3 = select(0.0f, data1_1048576[(alu21+i32(-1023))], alu23);
      var val4 = select(0.0f, data1_1048576[(alu21+i32(-1024))], alu23);
      var val5 = select(0.0f, data1_1048576[(alu21+i32(-1025))], (alu2&alu23));
      var val6 = select(0.0f, data1_1048576[(alu21+i32(-1052))], (alu1&alu3&alu23));
      var alu24 = (alu3&alu23);
      var val7 = select(0.0f, data1_1048576[(alu21+i32(-1053))], alu24);
      var val8 = select(0.0f, data1_1048576[(alu21+i32(-1054))], alu24);
      var val9 = select(0.0f, data1_1048576[(alu21+i32(-1055))], alu24);
      var val10 = select(0.0f, data1_1048576[(alu21+i32(-1056))], alu24);
      var val11 = select(0.0f, data1_1048576[(alu21+i32(-1057))], (alu2&alu3&alu23));
      var val12 = select(0.0f, data1_1048576[(alu21+i32(-988))], (alu1&alu4&alu23));
      var alu25 = (alu4&alu23);
      var val13 = select(0.0f, data1_1048576[(alu21+i32(-989))], alu25);
      var val14 = select(0.0f, data1_1048576[(alu21+i32(-990))], alu25);
      var val15 = select(0.0f, data1_1048576[(alu21+i32(-991))], alu25);
      var val16 = select(0.0f, data1_1048576[(alu21+i32(-992))], alu25);
      var val17 = select(0.0f, data1_1048576[(alu21+i32(-993))], (alu2&alu4&alu23));
      var alu26 = ((Lidx0*27)+(Lidx1*9)+(gidx2*3456));
      var val18 = data2_27648[(alu26+1)];
      var val19 = data2_27648[(alu26+1728)];
      var val20 = data2_27648[(alu26+1729)];
      var val21 = data2_27648[(alu26+1730)];
      var val22 = data2_27648[(alu26+1731)];
      var val23 = data2_27648[(alu26+1732)];
      var val24 = data2_27648[(alu26+1733)];
      var val25 = data2_27648[(alu26+1734)];
      var val26 = data2_27648[(alu26+1735)];
      var val27 = data2_27648[(alu26+1736)];
      var val28 = data2_27648[(alu26+2)];
      var val29 = data2_27648[(alu26+2592)];
      var val30 = data2_27648[(alu26+2593)];
      var val31 = data2_27648[(alu26+2594)];
      var val32 = data2_27648[(alu26+2595)];
      var val33 = data2_27648[(alu26+2596)];
      var val34 = data2_27648[(alu26+2597)];
      var val35 = data2_27648[(alu26+2598)];
      var val36 = data2_27648[(alu26+2599)];
      var val37 = data2_27648[(alu26+2600)];
      var val38 = data2_27648[(alu26+3)];
      var val39 = data2_27648[(alu26+4)];
      var val40 = data2_27648[(alu26+5)];
      var val41 = data2_27648[(alu26+6)];
      var val42 = data2_27648[(alu26+7)];
      var val43 = data2_27648[(alu26+8)];
      var val44 = data2_27648[(alu26+864)];
      var val45 = data2_27648[(alu26+865)];
      var val46 = data2_27648[(alu26+866)];
      var val47 = data2_27648[(alu26+867)];
      var val48 = data2_27648[(alu26+868)];
      var val49 = data2_27648[(alu26+869)];
      var val50 = data2_27648[(alu26+870)];
      var val51 = data2_27648[(alu26+871)];
      var val52 = data2_27648[(alu26+872)];
      var val53 = data2_27648[alu26];
      buf0[0] = (buf0[0]+(val11*val53)+(val10*val18)+(val9*val28)+(val5*val38)+(val4*val39)+(val3*val40)+(val17*val41)+(val16*val42)+(val15*val43));
      buf0[1] = (buf0[1]+(val11*val44)+(val10*val45)+(val9*val46)+(val5*val47)+(val4*val48)+(val3*val49)+(val17*val50)+(val16*val51)+(val15*val52));
      buf0[10] = (buf0[10]+(val9*val19)+(val8*val20)+(val7*val21)+(val3*val22)+(val2*val23)+(val1*val24)+(val15*val25)+(val14*val26)+(val13*val27));
      buf0[11] = (buf0[11]+(val9*val29)+(val8*val30)+(val7*val31)+(val3*val32)+(val2*val33)+(val1*val34)+(val15*val35)+(val14*val36)+(val13*val37));
      buf0[12] = (buf0[12]+(val8*val53)+(val7*val18)+(val6*val28)+(val2*val38)+(val1*val39)+(val0*val40)+(val14*val41)+(val13*val42)+(val12*val43));
      buf0[13] = (buf0[13]+(val8*val44)+(val7*val45)+(val6*val46)+(val2*val47)+(val1*val48)+(val0*val49)+(val14*val50)+(val13*val51)+(val12*val52));
      buf0[14] = (buf0[14]+(val8*val19)+(val7*val20)+(val6*val21)+(val2*val22)+(val1*val23)+(val0*val24)+(val14*val25)+(val13*val26)+(val12*val27));
      buf0[15] = (buf0[15]+(val8*val29)+(val7*val30)+(val6*val31)+(val2*val32)+(val1*val33)+(val0*val34)+(val14*val35)+(val13*val36)+(val12*val37));
      buf0[2] = (buf0[2]+(val11*val19)+(val10*val20)+(val9*val21)+(val5*val22)+(val4*val23)+(val3*val24)+(val17*val25)+(val16*val26)+(val15*val27));
      buf0[3] = (buf0[3]+(val11*val29)+(val10*val30)+(val9*val31)+(val5*val32)+(val4*val33)+(val3*val34)+(val17*val35)+(val16*val36)+(val15*val37));
      buf0[4] = (buf0[4]+(val10*val53)+(val9*val18)+(val8*val28)+(val4*val38)+(val3*val39)+(val2*val40)+(val16*val41)+(val15*val42)+(val14*val43));
      buf0[5] = (buf0[5]+(val10*val44)+(val9*val45)+(val8*val46)+(val4*val47)+(val3*val48)+(val2*val49)+(val16*val50)+(val15*val51)+(val14*val52));
      buf0[6] = (buf0[6]+(val10*val19)+(val9*val20)+(val8*val21)+(val4*val22)+(val3*val23)+(val2*val24)+(val16*val25)+(val15*val26)+(val14*val27));
      buf0[7] = (buf0[7]+(val10*val29)+(val9*val30)+(val8*val31)+(val4*val32)+(val3*val33)+(val2*val34)+(val16*val35)+(val15*val36)+(val14*val37));
      buf0[8] = (buf0[8]+(val9*val53)+(val8*val18)+(val7*val28)+(val3*val38)+(val2*val39)+(val1*val40)+(val15*val41)+(val14*val42)+(val13*val43));
      buf0[9] = (buf0[9]+(val9*val44)+(val8*val45)+(val7*val46)+(val3*val47)+(val2*val48)+(val1*val49)+(val15*val50)+(val14*val51)+(val13*val52));
    }
  }
  var alu45 = (alu0+cast1+bitcast<i32>((bitcast<u32>(gidx2)<<17u)));
  data0_1048576[alu45] = buf0[0];
  data0_1048576[(alu45+1)] = buf0[4];
  data0_1048576[(alu45+2)] = buf0[8];
  data0_1048576[(alu45+3)] = buf0[12];
  data0_1048576[(alu45+32768)] = buf0[1];
  data0_1048576[(alu45+32769)] = buf0[5];
  data0_1048576[(alu45+32770)] = buf0[9];
  data0_1048576[(alu45+32771)] = buf0[13];
  data0_1048576[(alu45+65536)] = buf0[2];
  data0_1048576[(alu45+65537)] = buf0[6];
  data0_1048576[(alu45+65538)] = buf0[10];
  data0_1048576[(alu45+65539)] = buf0[14];
  data0_1048576[(alu45+98304)] = buf0[3];
  data0_1048576[(alu45+98305)] = buf0[7];
  data0_1048576[(alu45+98306)] = buf0[11];
  data0_1048576[(alu45+98307)] = buf0[15];
}`;

const E_4_512_8_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_1048576:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 512 */
  var gidx1 = i32(gindex.y); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<18u))+bitcast<i32>((bitcast<u32>(lidx0)<<15u))));
  var val0 = data1_1048576[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_1048576[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_1048576[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_1048576[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_32[alu4];
  var val5 = data3_32[alu4];
  var val6 = data4_1048576[alu0];
  var val7 = data4_1048576[alu1];
  var val8 = data4_1048576[alu2];
  var val9 = data4_1048576[alu3];
  var alu5 = (1/val5);
  var alu6 = (((val0-val4)*alu5)+val6);
  var alu7 = (((val1-val4)*alu5)+val7);
  var alu8 = (((val2-val4)*alu5)+val8);
  var alu9 = (((val3-val4)*alu5)+val9);
  var alu10 = select(0.0f,alu6,(0.0f<alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  data0_1048576[alu0] = alu10;
  data0_1048576[alu1] = alu11;
  data0_1048576[alu2] = alu12;
  data0_1048576[alu3] = alu13;
}`;

const r_16_8_2_16_4_4_4_32_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_55296:array<f32>;
@compute @workgroup_size(2,16,4) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 16 */
  var lidx0 = i32(lindex.x); /* 2 */
  var lidx1 = i32(lindex.y); /* 16 */
  var lidx2 = i32(lindex.z); /* 4 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx0);
  var cast2 = bitcast<u32>(lidx1);
  var cast3 = bitcast<u32>(lidx2);
  var alu0 = (0<lidx1);
  var alu1 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu18 = (bitcast<i32>((cast2<<6u))+bitcast<i32>((cast3<<3u))+bitcast<i32>((bitcast<u32>(((bitcast<i32>((cast0<<2u))+bitcast<i32>((cast1<<1u))+Lidx1+31)&31))<<10u))+bitcast<i32>((bitcast<u32>(((((((((Lidx1+1)>>1u)+lidx0+1)>>1u)+gidx0+7)>>3u)+Lidx0+31)&31))<<15u)));
      var alu19 = (0<(gidx0+lidx0+Lidx1));
      var val0 = select(0.0f, data1_1048576[alu18], alu19);
      var alu20 = (alu1&alu19);
      var val1 = select(0.0f, data1_1048576[(alu18+i32(-1))], alu20);
      var alu21 = (alu0&alu19);
      var val2 = select(0.0f, data1_1048576[(alu18+i32(-25))], alu21);
      var val3 = select(0.0f, data1_1048576[(alu18+i32(-26))], alu21);
      var val4 = select(0.0f, data1_1048576[(alu18+i32(-27))], alu21);
      var val5 = select(0.0f, data1_1048576[(alu18+i32(-28))], alu21);
      var val6 = select(0.0f, data1_1048576[(alu18+i32(-29))], alu21);
      var val7 = select(0.0f, data1_1048576[(alu18+i32(-30))], alu21);
      var val8 = select(0.0f, data1_1048576[(alu18+i32(-31))], alu21);
      var val9 = select(0.0f, data1_1048576[(alu18+i32(-32))], alu21);
      var val10 = select(0.0f, data1_1048576[(alu18+i32(-33))], (alu1&alu0&alu19));
      var val11 = select(0.0f, data1_1048576[(alu18+1)], alu19);
      var val12 = select(0.0f, data1_1048576[(alu18+2)], alu19);
      var val13 = select(0.0f, data1_1048576[(alu18+3)], alu19);
      var val14 = select(0.0f, data1_1048576[(alu18+31)], alu20);
      var val15 = select(0.0f, data1_1048576[(alu18+32)], alu19);
      var val16 = select(0.0f, data1_1048576[(alu18+33)], alu19);
      var val17 = select(0.0f, data1_1048576[(alu18+34)], alu19);
      var val18 = select(0.0f, data1_1048576[(alu18+35)], alu19);
      var val19 = select(0.0f, data1_1048576[(alu18+36)], alu19);
      var val20 = select(0.0f, data1_1048576[(alu18+37)], alu19);
      var val21 = select(0.0f, data1_1048576[(alu18+38)], alu19);
      var val22 = select(0.0f, data1_1048576[(alu18+39)], alu19);
      var val23 = select(0.0f, data1_1048576[(alu18+4)], alu19);
      var val24 = select(0.0f, data1_1048576[(alu18+5)], alu19);
      var val25 = select(0.0f, data1_1048576[(alu18+6)], alu19);
      var val26 = select(0.0f, data1_1048576[(alu18+7)], alu19);
      var alu22 = ((Lidx0*27)+(Lidx1*9)+(gidx1*3456));
      var val27 = data2_55296[(alu22+1)];
      var val28 = data2_55296[(alu22+1728)];
      var val29 = data2_55296[(alu22+1729)];
      var val30 = data2_55296[(alu22+1730)];
      var val31 = data2_55296[(alu22+1731)];
      var val32 = data2_55296[(alu22+1732)];
      var val33 = data2_55296[(alu22+1733)];
      var val34 = data2_55296[(alu22+1734)];
      var val35 = data2_55296[(alu22+1735)];
      var val36 = data2_55296[(alu22+1736)];
      var val37 = data2_55296[(alu22+2)];
      var val38 = data2_55296[(alu22+2592)];
      var val39 = data2_55296[(alu22+2593)];
      var val40 = data2_55296[(alu22+2594)];
      var val41 = data2_55296[(alu22+2595)];
      var val42 = data2_55296[(alu22+2596)];
      var val43 = data2_55296[(alu22+2597)];
      var val44 = data2_55296[(alu22+2598)];
      var val45 = data2_55296[(alu22+2599)];
      var val46 = data2_55296[(alu22+2600)];
      var val47 = data2_55296[(alu22+3)];
      var val48 = data2_55296[(alu22+4)];
      var val49 = data2_55296[(alu22+5)];
      var val50 = data2_55296[(alu22+6)];
      var val51 = data2_55296[(alu22+7)];
      var val52 = data2_55296[(alu22+8)];
      var val53 = data2_55296[(alu22+864)];
      var val54 = data2_55296[(alu22+865)];
      var val55 = data2_55296[(alu22+866)];
      var val56 = data2_55296[(alu22+867)];
      var val57 = data2_55296[(alu22+868)];
      var val58 = data2_55296[(alu22+869)];
      var val59 = data2_55296[(alu22+870)];
      var val60 = data2_55296[(alu22+871)];
      var val61 = data2_55296[(alu22+872)];
      var val62 = data2_55296[alu22];
      buf0[0] = (buf0[0]+(val10*val62)+(val9*val27)+(val8*val37)+(val1*val47)+(val0*val48)+(val11*val49)+(val14*val50)+(val15*val51)+(val16*val52));
      buf0[1] = (buf0[1]+(val10*val53)+(val9*val54)+(val8*val55)+(val1*val56)+(val0*val57)+(val11*val58)+(val14*val59)+(val15*val60)+(val16*val61));
      buf0[10] = (buf0[10]+(val6*val28)+(val5*val29)+(val4*val30)+(val13*val31)+(val23*val32)+(val24*val33)+(val18*val34)+(val19*val35)+(val20*val36));
      buf0[11] = (buf0[11]+(val6*val38)+(val5*val39)+(val4*val40)+(val13*val41)+(val23*val42)+(val24*val43)+(val18*val44)+(val19*val45)+(val20*val46));
      buf0[12] = (buf0[12]+(val4*val62)+(val3*val27)+(val2*val37)+(val24*val47)+(val25*val48)+(val26*val49)+(val20*val50)+(val21*val51)+(val22*val52));
      buf0[13] = (buf0[13]+(val4*val53)+(val3*val54)+(val2*val55)+(val24*val56)+(val25*val57)+(val26*val58)+(val20*val59)+(val21*val60)+(val22*val61));
      buf0[14] = (buf0[14]+(val4*val28)+(val3*val29)+(val2*val30)+(val24*val31)+(val25*val32)+(val26*val33)+(val20*val34)+(val21*val35)+(val22*val36));
      buf0[15] = (buf0[15]+(val4*val38)+(val3*val39)+(val2*val40)+(val24*val41)+(val25*val42)+(val26*val43)+(val20*val44)+(val21*val45)+(val22*val46));
      buf0[2] = (buf0[2]+(val10*val28)+(val9*val29)+(val8*val30)+(val1*val31)+(val0*val32)+(val11*val33)+(val14*val34)+(val15*val35)+(val16*val36));
      buf0[3] = (buf0[3]+(val10*val38)+(val9*val39)+(val8*val40)+(val1*val41)+(val0*val42)+(val11*val43)+(val14*val44)+(val15*val45)+(val16*val46));
      buf0[4] = (buf0[4]+(val8*val62)+(val7*val27)+(val6*val37)+(val11*val47)+(val12*val48)+(val13*val49)+(val16*val50)+(val17*val51)+(val18*val52));
      buf0[5] = (buf0[5]+(val8*val53)+(val7*val54)+(val6*val55)+(val11*val56)+(val12*val57)+(val13*val58)+(val16*val59)+(val17*val60)+(val18*val61));
      buf0[6] = (buf0[6]+(val8*val28)+(val7*val29)+(val6*val30)+(val11*val31)+(val12*val32)+(val13*val33)+(val16*val34)+(val17*val35)+(val18*val36));
      buf0[7] = (buf0[7]+(val8*val38)+(val7*val39)+(val6*val40)+(val11*val41)+(val12*val42)+(val13*val43)+(val16*val44)+(val17*val45)+(val18*val46));
      buf0[8] = (buf0[8]+(val6*val62)+(val5*val27)+(val4*val37)+(val13*val47)+(val23*val48)+(val24*val49)+(val18*val50)+(val19*val51)+(val20*val52));
      buf0[9] = (buf0[9]+(val6*val53)+(val5*val54)+(val4*val55)+(val13*val56)+(val23*val57)+(val24*val58)+(val18*val59)+(val19*val60)+(val20*val61));
    }
  }
  var alu41 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast1<<8u))+(bitcast<i32>((cast2<<4u))+bitcast<i32>((cast3<<2u)))+bitcast<i32>((bitcast<u32>(gidx1)<<14u)));
  data0_262144[alu41] = buf0[0];
  data0_262144[(alu41+1)] = buf0[4];
  data0_262144[(alu41+12288)] = buf0[3];
  data0_262144[(alu41+12289)] = buf0[7];
  data0_262144[(alu41+12290)] = buf0[11];
  data0_262144[(alu41+12291)] = buf0[15];
  data0_262144[(alu41+2)] = buf0[8];
  data0_262144[(alu41+3)] = buf0[12];
  data0_262144[(alu41+4096)] = buf0[1];
  data0_262144[(alu41+4097)] = buf0[5];
  data0_262144[(alu41+4098)] = buf0[9];
  data0_262144[(alu41+4099)] = buf0[13];
  data0_262144[(alu41+8192)] = buf0[2];
  data0_262144[(alu41+8193)] = buf0[6];
  data0_262144[(alu41+8194)] = buf0[10];
  data0_262144[(alu41+8195)] = buf0[14];
}`;

const r_16_8_2_16_4_4_4_32 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_2048:array<f32>;
@compute @workgroup_size(2,16,4) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 2 */
  var lidx1 = i32(lindex.y); /* 16 */
  var lidx2 = i32(lindex.z); /* 4 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx0);
  var cast2 = bitcast<u32>(lidx1);
  var cast3 = bitcast<u32>(lidx2);
  var alu0 = (bitcast<i32>((cast0<<12u))+bitcast<i32>((cast1<<11u))+(bitcast<i32>((cast2<<6u))+bitcast<i32>((cast3<<3u))));
  var val0 = data1_1048576[alu0];
  var val1 = data1_1048576[(alu0+1015808)];
  var val2 = data1_1048576[(alu0+1015810)];
  var val3 = data1_1048576[(alu0+1015812)];
  var val4 = data1_1048576[(alu0+1015814)];
  var val5 = data1_1048576[(alu0+131072)];
  var val6 = data1_1048576[(alu0+131074)];
  var val7 = data1_1048576[(alu0+131076)];
  var val8 = data1_1048576[(alu0+131078)];
  var val9 = data1_1048576[(alu0+163840)];
  var val10 = data1_1048576[(alu0+163842)];
  var val11 = data1_1048576[(alu0+163844)];
  var val12 = data1_1048576[(alu0+163846)];
  var val13 = data1_1048576[(alu0+196608)];
  var val14 = data1_1048576[(alu0+196610)];
  var val15 = data1_1048576[(alu0+196612)];
  var val16 = data1_1048576[(alu0+196614)];
  var val17 = data1_1048576[(alu0+2)];
  var val18 = data1_1048576[(alu0+229376)];
  var val19 = data1_1048576[(alu0+229378)];
  var val20 = data1_1048576[(alu0+229380)];
  var val21 = data1_1048576[(alu0+229382)];
  var val22 = data1_1048576[(alu0+262144)];
  var val23 = data1_1048576[(alu0+262146)];
  var val24 = data1_1048576[(alu0+262148)];
  var val25 = data1_1048576[(alu0+262150)];
  var val26 = data1_1048576[(alu0+294912)];
  var val27 = data1_1048576[(alu0+294914)];
  var val28 = data1_1048576[(alu0+294916)];
  var val29 = data1_1048576[(alu0+294918)];
  var val30 = data1_1048576[(alu0+32768)];
  var val31 = data1_1048576[(alu0+327680)];
  var val32 = data1_1048576[(alu0+327682)];
  var val33 = data1_1048576[(alu0+327684)];
  var val34 = data1_1048576[(alu0+327686)];
  var val35 = data1_1048576[(alu0+32770)];
  var val36 = data1_1048576[(alu0+32772)];
  var val37 = data1_1048576[(alu0+32774)];
  var val38 = data1_1048576[(alu0+360448)];
  var val39 = data1_1048576[(alu0+360450)];
  var val40 = data1_1048576[(alu0+360452)];
  var val41 = data1_1048576[(alu0+360454)];
  var val42 = data1_1048576[(alu0+393216)];
  var val43 = data1_1048576[(alu0+393218)];
  var val44 = data1_1048576[(alu0+393220)];
  var val45 = data1_1048576[(alu0+393222)];
  var val46 = data1_1048576[(alu0+4)];
  var val47 = data1_1048576[(alu0+425984)];
  var val48 = data1_1048576[(alu0+425986)];
  var val49 = data1_1048576[(alu0+425988)];
  var val50 = data1_1048576[(alu0+425990)];
  var val51 = data1_1048576[(alu0+458752)];
  var val52 = data1_1048576[(alu0+458754)];
  var val53 = data1_1048576[(alu0+458756)];
  var val54 = data1_1048576[(alu0+458758)];
  var val55 = data1_1048576[(alu0+491520)];
  var val56 = data1_1048576[(alu0+491522)];
  var val57 = data1_1048576[(alu0+491524)];
  var val58 = data1_1048576[(alu0+491526)];
  var val59 = data1_1048576[(alu0+524288)];
  var val60 = data1_1048576[(alu0+524290)];
  var val61 = data1_1048576[(alu0+524292)];
  var val62 = data1_1048576[(alu0+524294)];
  var val63 = data1_1048576[(alu0+557056)];
  var val64 = data1_1048576[(alu0+557058)];
  var val65 = data1_1048576[(alu0+557060)];
  var val66 = data1_1048576[(alu0+557062)];
  var val67 = data1_1048576[(alu0+589824)];
  var val68 = data1_1048576[(alu0+589826)];
  var val69 = data1_1048576[(alu0+589828)];
  var val70 = data1_1048576[(alu0+589830)];
  var val71 = data1_1048576[(alu0+6)];
  var val72 = data1_1048576[(alu0+622592)];
  var val73 = data1_1048576[(alu0+622594)];
  var val74 = data1_1048576[(alu0+622596)];
  var val75 = data1_1048576[(alu0+622598)];
  var val76 = data1_1048576[(alu0+65536)];
  var val77 = data1_1048576[(alu0+655360)];
  var val78 = data1_1048576[(alu0+655362)];
  var val79 = data1_1048576[(alu0+655364)];
  var val80 = data1_1048576[(alu0+655366)];
  var val81 = data1_1048576[(alu0+65538)];
  var val82 = data1_1048576[(alu0+65540)];
  var val83 = data1_1048576[(alu0+65542)];
  var val84 = data1_1048576[(alu0+688128)];
  var val85 = data1_1048576[(alu0+688130)];
  var val86 = data1_1048576[(alu0+688132)];
  var val87 = data1_1048576[(alu0+688134)];
  var val88 = data1_1048576[(alu0+720896)];
  var val89 = data1_1048576[(alu0+720898)];
  var val90 = data1_1048576[(alu0+720900)];
  var val91 = data1_1048576[(alu0+720902)];
  var val92 = data1_1048576[(alu0+753664)];
  var val93 = data1_1048576[(alu0+753666)];
  var val94 = data1_1048576[(alu0+753668)];
  var val95 = data1_1048576[(alu0+753670)];
  var val96 = data1_1048576[(alu0+786432)];
  var val97 = data1_1048576[(alu0+786434)];
  var val98 = data1_1048576[(alu0+786436)];
  var val99 = data1_1048576[(alu0+786438)];
  var val100 = data1_1048576[(alu0+819200)];
  var val101 = data1_1048576[(alu0+819202)];
  var val102 = data1_1048576[(alu0+819204)];
  var val103 = data1_1048576[(alu0+819206)];
  var val104 = data1_1048576[(alu0+851968)];
  var val105 = data1_1048576[(alu0+851970)];
  var val106 = data1_1048576[(alu0+851972)];
  var val107 = data1_1048576[(alu0+851974)];
  var val108 = data1_1048576[(alu0+884736)];
  var val109 = data1_1048576[(alu0+884738)];
  var val110 = data1_1048576[(alu0+884740)];
  var val111 = data1_1048576[(alu0+884742)];
  var val112 = data1_1048576[(alu0+917504)];
  var val113 = data1_1048576[(alu0+917506)];
  var val114 = data1_1048576[(alu0+917508)];
  var val115 = data1_1048576[(alu0+917510)];
  var val116 = data1_1048576[(alu0+950272)];
  var val117 = data1_1048576[(alu0+950274)];
  var val118 = data1_1048576[(alu0+950276)];
  var val119 = data1_1048576[(alu0+950278)];
  var val120 = data1_1048576[(alu0+98304)];
  var val121 = data1_1048576[(alu0+983040)];
  var val122 = data1_1048576[(alu0+983042)];
  var val123 = data1_1048576[(alu0+983044)];
  var val124 = data1_1048576[(alu0+983046)];
  var val125 = data1_1048576[(alu0+98306)];
  var val126 = data1_1048576[(alu0+98308)];
  var val127 = data1_1048576[(alu0+98310)];
  var gidx1 = i32(gindex.y); /* 16 */
  var cast4 = bitcast<u32>(gidx1);
  var cast5 = bitcast<i32>((cast4<<7u));
  var val128 = data2_2048[cast5];
  var val129 = data2_2048[(cast5+1)];
  var val130 = data2_2048[(cast5+10)];
  var val131 = data2_2048[(cast5+100)];
  var val132 = data2_2048[(cast5+101)];
  var val133 = data2_2048[(cast5+102)];
  var val134 = data2_2048[(cast5+103)];
  var val135 = data2_2048[(cast5+104)];
  var val136 = data2_2048[(cast5+105)];
  var val137 = data2_2048[(cast5+106)];
  var val138 = data2_2048[(cast5+107)];
  var val139 = data2_2048[(cast5+108)];
  var val140 = data2_2048[(cast5+109)];
  var val141 = data2_2048[(cast5+11)];
  var val142 = data2_2048[(cast5+110)];
  var val143 = data2_2048[(cast5+111)];
  var val144 = data2_2048[(cast5+112)];
  var val145 = data2_2048[(cast5+113)];
  var val146 = data2_2048[(cast5+114)];
  var val147 = data2_2048[(cast5+115)];
  var val148 = data2_2048[(cast5+116)];
  var val149 = data2_2048[(cast5+117)];
  var val150 = data2_2048[(cast5+118)];
  var val151 = data2_2048[(cast5+119)];
  var val152 = data2_2048[(cast5+12)];
  var val153 = data2_2048[(cast5+120)];
  var val154 = data2_2048[(cast5+121)];
  var val155 = data2_2048[(cast5+122)];
  var val156 = data2_2048[(cast5+123)];
  var val157 = data2_2048[(cast5+124)];
  var val158 = data2_2048[(cast5+125)];
  var val159 = data2_2048[(cast5+126)];
  var val160 = data2_2048[(cast5+127)];
  var val161 = data2_2048[(cast5+13)];
  var val162 = data2_2048[(cast5+14)];
  var val163 = data2_2048[(cast5+15)];
  var val164 = data2_2048[(cast5+16)];
  var val165 = data2_2048[(cast5+17)];
  var val166 = data2_2048[(cast5+18)];
  var val167 = data2_2048[(cast5+19)];
  var val168 = data2_2048[(cast5+2)];
  var val169 = data2_2048[(cast5+20)];
  var val170 = data2_2048[(cast5+21)];
  var val171 = data2_2048[(cast5+22)];
  var val172 = data2_2048[(cast5+23)];
  var val173 = data2_2048[(cast5+24)];
  var val174 = data2_2048[(cast5+25)];
  var val175 = data2_2048[(cast5+26)];
  var val176 = data2_2048[(cast5+27)];
  var val177 = data2_2048[(cast5+28)];
  var val178 = data2_2048[(cast5+29)];
  var val179 = data2_2048[(cast5+3)];
  var val180 = data2_2048[(cast5+30)];
  var val181 = data2_2048[(cast5+31)];
  var val182 = data2_2048[(cast5+32)];
  var val183 = data2_2048[(cast5+33)];
  var val184 = data2_2048[(cast5+34)];
  var val185 = data2_2048[(cast5+35)];
  var val186 = data2_2048[(cast5+36)];
  var val187 = data2_2048[(cast5+37)];
  var val188 = data2_2048[(cast5+38)];
  var val189 = data2_2048[(cast5+39)];
  var val190 = data2_2048[(cast5+4)];
  var val191 = data2_2048[(cast5+40)];
  var val192 = data2_2048[(cast5+41)];
  var val193 = data2_2048[(cast5+42)];
  var val194 = data2_2048[(cast5+43)];
  var val195 = data2_2048[(cast5+44)];
  var val196 = data2_2048[(cast5+45)];
  var val197 = data2_2048[(cast5+46)];
  var val198 = data2_2048[(cast5+47)];
  var val199 = data2_2048[(cast5+48)];
  var val200 = data2_2048[(cast5+49)];
  var val201 = data2_2048[(cast5+5)];
  var val202 = data2_2048[(cast5+50)];
  var val203 = data2_2048[(cast5+51)];
  var val204 = data2_2048[(cast5+52)];
  var val205 = data2_2048[(cast5+53)];
  var val206 = data2_2048[(cast5+54)];
  var val207 = data2_2048[(cast5+55)];
  var val208 = data2_2048[(cast5+56)];
  var val209 = data2_2048[(cast5+57)];
  var val210 = data2_2048[(cast5+58)];
  var val211 = data2_2048[(cast5+59)];
  var val212 = data2_2048[(cast5+6)];
  var val213 = data2_2048[(cast5+60)];
  var val214 = data2_2048[(cast5+61)];
  var val215 = data2_2048[(cast5+62)];
  var val216 = data2_2048[(cast5+63)];
  var val217 = data2_2048[(cast5+64)];
  var val218 = data2_2048[(cast5+65)];
  var val219 = data2_2048[(cast5+66)];
  var val220 = data2_2048[(cast5+67)];
  var val221 = data2_2048[(cast5+68)];
  var val222 = data2_2048[(cast5+69)];
  var val223 = data2_2048[(cast5+7)];
  var val224 = data2_2048[(cast5+70)];
  var val225 = data2_2048[(cast5+71)];
  var val226 = data2_2048[(cast5+72)];
  var val227 = data2_2048[(cast5+73)];
  var val228 = data2_2048[(cast5+74)];
  var val229 = data2_2048[(cast5+75)];
  var val230 = data2_2048[(cast5+76)];
  var val231 = data2_2048[(cast5+77)];
  var val232 = data2_2048[(cast5+78)];
  var val233 = data2_2048[(cast5+79)];
  var val234 = data2_2048[(cast5+8)];
  var val235 = data2_2048[(cast5+80)];
  var val236 = data2_2048[(cast5+81)];
  var val237 = data2_2048[(cast5+82)];
  var val238 = data2_2048[(cast5+83)];
  var val239 = data2_2048[(cast5+84)];
  var val240 = data2_2048[(cast5+85)];
  var val241 = data2_2048[(cast5+86)];
  var val242 = data2_2048[(cast5+87)];
  var val243 = data2_2048[(cast5+88)];
  var val244 = data2_2048[(cast5+89)];
  var val245 = data2_2048[(cast5+9)];
  var val246 = data2_2048[(cast5+90)];
  var val247 = data2_2048[(cast5+91)];
  var val248 = data2_2048[(cast5+92)];
  var val249 = data2_2048[(cast5+93)];
  var val250 = data2_2048[(cast5+94)];
  var val251 = data2_2048[(cast5+95)];
  var val252 = data2_2048[(cast5+96)];
  var val253 = data2_2048[(cast5+97)];
  var val254 = data2_2048[(cast5+98)];
  var val255 = data2_2048[(cast5+99)];
  var alu1 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast1<<8u))+(bitcast<i32>((cast2<<4u))+bitcast<i32>((cast3<<2u)))+bitcast<i32>((cast4<<14u)));
  data0_262144[alu1] = ((val0*val128)+(val30*val129)+(val76*val168)+(val120*val179)+(val5*val190)+(val9*val201)+(val13*val212)+(val18*val223)+(val22*val234)+(val26*val245)+(val31*val130)+(val38*val141)+(val42*val152)+(val47*val161)+(val51*val162)+(val55*val163)+(val59*val164)+(val63*val165)+(val67*val166)+(val72*val167)+(val77*val169)+(val84*val170)+(val88*val171)+(val92*val172)+(val96*val173)+(val100*val174)+(val104*val175)+(val108*val176)+(val112*val177)+(val116*val178)+(val121*val180)+(val1*val181));
  data0_262144[(alu1+1)] = ((val17*val128)+(val35*val129)+(val81*val168)+(val125*val179)+(val6*val190)+(val10*val201)+(val14*val212)+(val19*val223)+(val23*val234)+(val27*val245)+(val32*val130)+(val39*val141)+(val43*val152)+(val48*val161)+(val52*val162)+(val56*val163)+(val60*val164)+(val64*val165)+(val68*val166)+(val73*val167)+(val78*val169)+(val85*val170)+(val89*val171)+(val93*val172)+(val97*val173)+(val101*val174)+(val105*val175)+(val109*val176)+(val113*val177)+(val117*val178)+(val122*val180)+(val2*val181));
  data0_262144[(alu1+12288)] = ((val0*val252)+(val30*val253)+(val76*val254)+(val120*val255)+(val5*val131)+(val9*val132)+(val13*val133)+(val18*val134)+(val22*val135)+(val26*val136)+(val31*val137)+(val38*val138)+(val42*val139)+(val47*val140)+(val51*val142)+(val55*val143)+(val59*val144)+(val63*val145)+(val67*val146)+(val72*val147)+(val77*val148)+(val84*val149)+(val88*val150)+(val92*val151)+(val96*val153)+(val100*val154)+(val104*val155)+(val108*val156)+(val112*val157)+(val116*val158)+(val121*val159)+(val1*val160));
  data0_262144[(alu1+12289)] = ((val17*val252)+(val35*val253)+(val81*val254)+(val125*val255)+(val6*val131)+(val10*val132)+(val14*val133)+(val19*val134)+(val23*val135)+(val27*val136)+(val32*val137)+(val39*val138)+(val43*val139)+(val48*val140)+(val52*val142)+(val56*val143)+(val60*val144)+(val64*val145)+(val68*val146)+(val73*val147)+(val78*val148)+(val85*val149)+(val89*val150)+(val93*val151)+(val97*val153)+(val101*val154)+(val105*val155)+(val109*val156)+(val113*val157)+(val117*val158)+(val122*val159)+(val2*val160));
  data0_262144[(alu1+12290)] = ((val46*val252)+(val36*val253)+(val82*val254)+(val126*val255)+(val7*val131)+(val11*val132)+(val15*val133)+(val20*val134)+(val24*val135)+(val28*val136)+(val33*val137)+(val40*val138)+(val44*val139)+(val49*val140)+(val53*val142)+(val57*val143)+(val61*val144)+(val65*val145)+(val69*val146)+(val74*val147)+(val79*val148)+(val86*val149)+(val90*val150)+(val94*val151)+(val98*val153)+(val102*val154)+(val106*val155)+(val110*val156)+(val114*val157)+(val118*val158)+(val123*val159)+(val3*val160));
  data0_262144[(alu1+12291)] = ((val71*val252)+(val37*val253)+(val83*val254)+(val127*val255)+(val8*val131)+(val12*val132)+(val16*val133)+(val21*val134)+(val25*val135)+(val29*val136)+(val34*val137)+(val41*val138)+(val45*val139)+(val50*val140)+(val54*val142)+(val58*val143)+(val62*val144)+(val66*val145)+(val70*val146)+(val75*val147)+(val80*val148)+(val87*val149)+(val91*val150)+(val95*val151)+(val99*val153)+(val103*val154)+(val107*val155)+(val111*val156)+(val115*val157)+(val119*val158)+(val124*val159)+(val4*val160));
  data0_262144[(alu1+2)] = ((val46*val128)+(val36*val129)+(val82*val168)+(val126*val179)+(val7*val190)+(val11*val201)+(val15*val212)+(val20*val223)+(val24*val234)+(val28*val245)+(val33*val130)+(val40*val141)+(val44*val152)+(val49*val161)+(val53*val162)+(val57*val163)+(val61*val164)+(val65*val165)+(val69*val166)+(val74*val167)+(val79*val169)+(val86*val170)+(val90*val171)+(val94*val172)+(val98*val173)+(val102*val174)+(val106*val175)+(val110*val176)+(val114*val177)+(val118*val178)+(val123*val180)+(val3*val181));
  data0_262144[(alu1+3)] = ((val71*val128)+(val37*val129)+(val83*val168)+(val127*val179)+(val8*val190)+(val12*val201)+(val16*val212)+(val21*val223)+(val25*val234)+(val29*val245)+(val34*val130)+(val41*val141)+(val45*val152)+(val50*val161)+(val54*val162)+(val58*val163)+(val62*val164)+(val66*val165)+(val70*val166)+(val75*val167)+(val80*val169)+(val87*val170)+(val91*val171)+(val95*val172)+(val99*val173)+(val103*val174)+(val107*val175)+(val111*val176)+(val115*val177)+(val119*val178)+(val124*val180)+(val4*val181));
  data0_262144[(alu1+4096)] = ((val0*val182)+(val30*val183)+(val76*val184)+(val120*val185)+(val5*val186)+(val9*val187)+(val13*val188)+(val18*val189)+(val22*val191)+(val26*val192)+(val31*val193)+(val38*val194)+(val42*val195)+(val47*val196)+(val51*val197)+(val55*val198)+(val59*val199)+(val63*val200)+(val67*val202)+(val72*val203)+(val77*val204)+(val84*val205)+(val88*val206)+(val92*val207)+(val96*val208)+(val100*val209)+(val104*val210)+(val108*val211)+(val112*val213)+(val116*val214)+(val121*val215)+(val1*val216));
  data0_262144[(alu1+4097)] = ((val17*val182)+(val35*val183)+(val81*val184)+(val125*val185)+(val6*val186)+(val10*val187)+(val14*val188)+(val19*val189)+(val23*val191)+(val27*val192)+(val32*val193)+(val39*val194)+(val43*val195)+(val48*val196)+(val52*val197)+(val56*val198)+(val60*val199)+(val64*val200)+(val68*val202)+(val73*val203)+(val78*val204)+(val85*val205)+(val89*val206)+(val93*val207)+(val97*val208)+(val101*val209)+(val105*val210)+(val109*val211)+(val113*val213)+(val117*val214)+(val122*val215)+(val2*val216));
  data0_262144[(alu1+4098)] = ((val46*val182)+(val36*val183)+(val82*val184)+(val126*val185)+(val7*val186)+(val11*val187)+(val15*val188)+(val20*val189)+(val24*val191)+(val28*val192)+(val33*val193)+(val40*val194)+(val44*val195)+(val49*val196)+(val53*val197)+(val57*val198)+(val61*val199)+(val65*val200)+(val69*val202)+(val74*val203)+(val79*val204)+(val86*val205)+(val90*val206)+(val94*val207)+(val98*val208)+(val102*val209)+(val106*val210)+(val110*val211)+(val114*val213)+(val118*val214)+(val123*val215)+(val3*val216));
  data0_262144[(alu1+4099)] = ((val71*val182)+(val37*val183)+(val83*val184)+(val127*val185)+(val8*val186)+(val12*val187)+(val16*val188)+(val21*val189)+(val25*val191)+(val29*val192)+(val34*val193)+(val41*val194)+(val45*val195)+(val50*val196)+(val54*val197)+(val58*val198)+(val62*val199)+(val66*val200)+(val70*val202)+(val75*val203)+(val80*val204)+(val87*val205)+(val91*val206)+(val95*val207)+(val99*val208)+(val103*val209)+(val107*val210)+(val111*val211)+(val115*val213)+(val119*val214)+(val124*val215)+(val4*val216));
  data0_262144[(alu1+8192)] = ((val0*val217)+(val30*val218)+(val76*val219)+(val120*val220)+(val5*val221)+(val9*val222)+(val13*val224)+(val18*val225)+(val22*val226)+(val26*val227)+(val31*val228)+(val38*val229)+(val42*val230)+(val47*val231)+(val51*val232)+(val55*val233)+(val59*val235)+(val63*val236)+(val67*val237)+(val72*val238)+(val77*val239)+(val84*val240)+(val88*val241)+(val92*val242)+(val96*val243)+(val100*val244)+(val104*val246)+(val108*val247)+(val112*val248)+(val116*val249)+(val121*val250)+(val1*val251));
  data0_262144[(alu1+8193)] = ((val17*val217)+(val35*val218)+(val81*val219)+(val125*val220)+(val6*val221)+(val10*val222)+(val14*val224)+(val19*val225)+(val23*val226)+(val27*val227)+(val32*val228)+(val39*val229)+(val43*val230)+(val48*val231)+(val52*val232)+(val56*val233)+(val60*val235)+(val64*val236)+(val68*val237)+(val73*val238)+(val78*val239)+(val85*val240)+(val89*val241)+(val93*val242)+(val97*val243)+(val101*val244)+(val105*val246)+(val109*val247)+(val113*val248)+(val117*val249)+(val122*val250)+(val2*val251));
  data0_262144[(alu1+8194)] = ((val46*val217)+(val36*val218)+(val82*val219)+(val126*val220)+(val7*val221)+(val11*val222)+(val15*val224)+(val20*val225)+(val24*val226)+(val28*val227)+(val33*val228)+(val40*val229)+(val44*val230)+(val49*val231)+(val53*val232)+(val57*val233)+(val61*val235)+(val65*val236)+(val69*val237)+(val74*val238)+(val79*val239)+(val86*val240)+(val90*val241)+(val94*val242)+(val98*val243)+(val102*val244)+(val106*val246)+(val110*val247)+(val114*val248)+(val118*val249)+(val123*val250)+(val3*val251));
  data0_262144[(alu1+8195)] = ((val71*val217)+(val37*val218)+(val83*val219)+(val127*val220)+(val8*val221)+(val12*val222)+(val16*val224)+(val21*val225)+(val25*val226)+(val29*val227)+(val34*val228)+(val41*val229)+(val45*val230)+(val50*val231)+(val54*val232)+(val58*val233)+(val62*val235)+(val66*val236)+(val70*val237)+(val75*val238)+(val80*val239)+(val87*val240)+(val91*val241)+(val95*val242)+(val99*val243)+(val103*val244)+(val107*val246)+(val111*val247)+(val115*val248)+(val119*val249)+(val124*val250)+(val4*val251));
}`;

const r_64_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_64:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_262144[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val1 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_64[gidx0] = (buf1[0]*0.000244140625f);
  }
}`;

const r_64_16_256_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_64:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 64 */
  var val0 = data2_64[gidx0];
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_262144[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_64[gidx0] = sqrt(((buf1[0]*0.000244140625f)+9.999999747378752e-06f));
  }
}`;

const r_16_8_2_16_4_4_4_64_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_64:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_110592:array<f32>;
@compute @workgroup_size(2,16,4) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 16 */
  var lidx0 = i32(lindex.x); /* 2 */
  var lidx1 = i32(lindex.y); /* 16 */
  var lidx2 = i32(lindex.z); /* 4 */
  var cast0 = bitcast<u32>(gidx0);
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<8u)));
  var alu1 = (bitcast<i32>((bitcast<u32>(lidx1)<<4u))+bitcast<i32>((bitcast<u32>(lidx2)<<2u)));
  var alu2 = (lidx1<15);
  var alu3 = (lidx2<3);
  var alu4 = (0<lidx1);
  var alu5 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val0 = data2_64[Lidx0];
    var val1 = data3_64[Lidx0];
    var alu22 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu23 = (alu0+bitcast<i32>((bitcast<u32>(Lidx1)<<8u))+alu1+bitcast<i32>((bitcast<u32>(Lidx0)<<12u)));
      var alu24 = ((0<(gidx0+lidx0+Lidx1))&((bitcast<i32>((cast0<<1u))+lidx0+Lidx1)<17));
      var val2 = select(0.0f, data1_262144[(alu23+i32(-236))], (alu3&alu2&alu24));
      var alu25 = (alu2&alu24);
      var val3 = select(0.0f, data1_262144[(alu23+i32(-237))], alu25);
      var val4 = select(0.0f, data1_262144[(alu23+i32(-238))], alu25);
      var val5 = select(0.0f, data1_262144[(alu23+i32(-239))], alu25);
      var val6 = select(0.0f, data1_262144[(alu23+i32(-240))], alu25);
      var val7 = select(0.0f, data1_262144[(alu23+i32(-241))], (alu5&alu2&alu24));
      var val8 = select(0.0f, data1_262144[(alu23+i32(-252))], (alu3&alu24));
      var val9 = select(0.0f, data1_262144[(alu23+i32(-253))], alu24);
      var val10 = select(0.0f, data1_262144[(alu23+i32(-254))], alu24);
      var val11 = select(0.0f, data1_262144[(alu23+i32(-255))], alu24);
      var val12 = select(0.0f, data1_262144[(alu23+i32(-256))], alu24);
      var val13 = select(0.0f, data1_262144[(alu23+i32(-257))], (alu5&alu24));
      var val14 = select(0.0f, data1_262144[(alu23+i32(-268))], (alu3&alu4&alu24));
      var alu26 = (alu4&alu24);
      var val15 = select(0.0f, data1_262144[(alu23+i32(-269))], alu26);
      var val16 = select(0.0f, data1_262144[(alu23+i32(-270))], alu26);
      var val17 = select(0.0f, data1_262144[(alu23+i32(-271))], alu26);
      var val18 = select(0.0f, data1_262144[(alu23+i32(-272))], alu26);
      var val19 = select(0.0f, data1_262144[(alu23+i32(-273))], (alu5&alu4&alu24));
      var alu27 = ((Lidx0*27)+(Lidx1*9)+(gidx1*6912));
      var val20 = data4_110592[(alu27+1)];
      var val21 = data4_110592[(alu27+1728)];
      var val22 = data4_110592[(alu27+1729)];
      var val23 = data4_110592[(alu27+1730)];
      var val24 = data4_110592[(alu27+1731)];
      var val25 = data4_110592[(alu27+1732)];
      var val26 = data4_110592[(alu27+1733)];
      var val27 = data4_110592[(alu27+1734)];
      var val28 = data4_110592[(alu27+1735)];
      var val29 = data4_110592[(alu27+1736)];
      var val30 = data4_110592[(alu27+2)];
      var val31 = data4_110592[(alu27+3)];
      var val32 = data4_110592[(alu27+3456)];
      var val33 = data4_110592[(alu27+3457)];
      var val34 = data4_110592[(alu27+3458)];
      var val35 = data4_110592[(alu27+3459)];
      var val36 = data4_110592[(alu27+3460)];
      var val37 = data4_110592[(alu27+3461)];
      var val38 = data4_110592[(alu27+3462)];
      var val39 = data4_110592[(alu27+3463)];
      var val40 = data4_110592[(alu27+3464)];
      var val41 = data4_110592[(alu27+4)];
      var val42 = data4_110592[(alu27+5)];
      var val43 = data4_110592[(alu27+5184)];
      var val44 = data4_110592[(alu27+5185)];
      var val45 = data4_110592[(alu27+5186)];
      var val46 = data4_110592[(alu27+5187)];
      var val47 = data4_110592[(alu27+5188)];
      var val48 = data4_110592[(alu27+5189)];
      var val49 = data4_110592[(alu27+5190)];
      var val50 = data4_110592[(alu27+5191)];
      var val51 = data4_110592[(alu27+5192)];
      var val52 = data4_110592[(alu27+6)];
      var val53 = data4_110592[(alu27+7)];
      var val54 = data4_110592[(alu27+8)];
      var val55 = data4_110592[alu27];
      var alu28 = ((val18-val0)*alu22);
      var alu29 = ((val19-val0)*alu22);
      var alu30 = (alu24&alu4);
      var alu31 = select(0.0f,alu28,(0.0f<alu28));
      var alu32 = select(0.0f,alu31,alu30);
      var alu33 = select(0.0f,alu29,(0.0f<alu29));
      var alu34 = select(0.0f,alu33,(alu30&alu5));
      var alu35 = ((val17-val0)*alu22);
      var alu36 = select(0.0f,alu35,(0.0f<alu35));
      var alu37 = select(0.0f,alu36,alu30);
      var alu38 = ((val13-val0)*alu22);
      var alu39 = select(0.0f,alu38,(0.0f<alu38));
      var alu40 = select(0.0f,alu39,(alu24&alu5));
      var alu41 = ((val12-val0)*alu22);
      var alu42 = select(0.0f,alu41,(0.0f<alu41));
      var alu43 = select(0.0f,alu42,alu24);
      var alu44 = ((val11-val0)*alu22);
      var alu45 = select(0.0f,alu44,(0.0f<alu44));
      var alu46 = select(0.0f,alu45,alu24);
      var alu47 = ((val7-val0)*alu22);
      var alu48 = (alu24&alu2);
      var alu49 = select(0.0f,alu47,(0.0f<alu47));
      var alu50 = select(0.0f,alu49,(alu48&alu5));
      var alu51 = ((val6-val0)*alu22);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu48);
      var alu54 = ((val5-val0)*alu22);
      var alu55 = select(0.0f,alu54,(0.0f<alu54));
      var alu56 = select(0.0f,alu55,alu48);
      var alu57 = ((val16-val0)*alu22);
      var alu58 = select(0.0f,alu57,(0.0f<alu57));
      var alu59 = select(0.0f,alu58,alu30);
      var alu60 = ((val15-val0)*alu22);
      var alu61 = select(0.0f,alu60,(0.0f<alu60));
      var alu62 = select(0.0f,alu61,alu30);
      var alu63 = ((val10-val0)*alu22);
      var alu64 = select(0.0f,alu63,(0.0f<alu63));
      var alu65 = select(0.0f,alu64,alu24);
      var alu66 = ((val9-val0)*alu22);
      var alu67 = select(0.0f,alu66,(0.0f<alu66));
      var alu68 = select(0.0f,alu67,alu24);
      var alu69 = ((val4-val0)*alu22);
      var alu70 = select(0.0f,alu69,(0.0f<alu69));
      var alu71 = select(0.0f,alu70,alu48);
      var alu72 = ((val3-val0)*alu22);
      var alu73 = select(0.0f,alu72,(0.0f<alu72));
      var alu74 = select(0.0f,alu73,alu48);
      var alu75 = ((val14-val0)*alu22);
      var alu76 = select(0.0f,alu75,(0.0f<alu75));
      var alu77 = select(0.0f,alu76,(alu30&alu3));
      var alu78 = ((val8-val0)*alu22);
      var alu79 = select(0.0f,alu78,(0.0f<alu78));
      var alu80 = select(0.0f,alu79,(alu24&alu3));
      var alu81 = ((val2-val0)*alu22);
      var alu82 = select(0.0f,alu81,(0.0f<alu81));
      var alu83 = select(0.0f,alu82,(alu48&alu3));
      buf0[0] = (buf0[0]+(alu34*val55)+(alu32*val20)+(alu37*val30)+(alu40*val31)+(alu43*val41)+(alu46*val42)+(alu50*val52)+(alu53*val53)+(alu56*val54));
      buf0[1] = (buf0[1]+(alu34*val21)+(alu32*val22)+(alu37*val23)+(alu40*val24)+(alu43*val25)+(alu46*val26)+(alu50*val27)+(alu53*val28)+(alu56*val29));
      buf0[10] = (buf0[10]+(alu37*val32)+(alu59*val33)+(alu62*val34)+(alu46*val35)+(alu65*val36)+(alu68*val37)+(alu56*val38)+(alu71*val39)+(alu74*val40));
      buf0[11] = (buf0[11]+(alu37*val43)+(alu59*val44)+(alu62*val45)+(alu46*val46)+(alu65*val47)+(alu68*val48)+(alu56*val49)+(alu71*val50)+(alu74*val51));
      buf0[12] = (buf0[12]+(alu59*val55)+(alu62*val20)+(alu77*val30)+(alu65*val31)+(alu68*val41)+(alu80*val42)+(alu71*val52)+(alu74*val53)+(alu83*val54));
      buf0[13] = (buf0[13]+(alu59*val21)+(alu62*val22)+(alu77*val23)+(alu65*val24)+(alu68*val25)+(alu80*val26)+(alu71*val27)+(alu74*val28)+(alu83*val29));
      buf0[14] = (buf0[14]+(alu59*val32)+(alu62*val33)+(alu77*val34)+(alu65*val35)+(alu68*val36)+(alu80*val37)+(alu71*val38)+(alu74*val39)+(alu83*val40));
      buf0[15] = (buf0[15]+(alu59*val43)+(alu62*val44)+(alu77*val45)+(alu65*val46)+(alu68*val47)+(alu80*val48)+(alu71*val49)+(alu74*val50)+(alu83*val51));
      buf0[2] = (buf0[2]+(alu34*val32)+(alu32*val33)+(alu37*val34)+(alu40*val35)+(alu43*val36)+(alu46*val37)+(alu50*val38)+(alu53*val39)+(alu56*val40));
      buf0[3] = (buf0[3]+(alu34*val43)+(alu32*val44)+(alu37*val45)+(alu40*val46)+(alu43*val47)+(alu46*val48)+(alu50*val49)+(alu53*val50)+(alu56*val51));
      buf0[4] = (buf0[4]+(alu32*val55)+(alu37*val20)+(alu59*val30)+(alu43*val31)+(alu46*val41)+(alu65*val42)+(alu53*val52)+(alu56*val53)+(alu71*val54));
      buf0[5] = (buf0[5]+(alu32*val21)+(alu37*val22)+(alu59*val23)+(alu43*val24)+(alu46*val25)+(alu65*val26)+(alu53*val27)+(alu56*val28)+(alu71*val29));
      buf0[6] = (buf0[6]+(alu32*val32)+(alu37*val33)+(alu59*val34)+(alu43*val35)+(alu46*val36)+(alu65*val37)+(alu53*val38)+(alu56*val39)+(alu71*val40));
      buf0[7] = (buf0[7]+(alu32*val43)+(alu37*val44)+(alu59*val45)+(alu43*val46)+(alu46*val47)+(alu65*val48)+(alu53*val49)+(alu56*val50)+(alu71*val51));
      buf0[8] = (buf0[8]+(alu37*val55)+(alu59*val20)+(alu62*val30)+(alu46*val31)+(alu65*val41)+(alu68*val42)+(alu56*val52)+(alu71*val53)+(alu74*val54));
      buf0[9] = (buf0[9]+(alu37*val21)+(alu59*val22)+(alu62*val23)+(alu46*val24)+(alu65*val25)+(alu68*val26)+(alu56*val27)+(alu71*val28)+(alu74*val29));
    }
  }
  var alu102 = (alu0+alu1+bitcast<i32>((bitcast<u32>(gidx1)<<14u)));
  data0_262144[alu102] = buf0[0];
  data0_262144[(alu102+1)] = buf0[4];
  data0_262144[(alu102+12288)] = buf0[3];
  data0_262144[(alu102+12289)] = buf0[7];
  data0_262144[(alu102+12290)] = buf0[11];
  data0_262144[(alu102+12291)] = buf0[15];
  data0_262144[(alu102+2)] = buf0[8];
  data0_262144[(alu102+3)] = buf0[12];
  data0_262144[(alu102+4096)] = buf0[1];
  data0_262144[(alu102+4097)] = buf0[5];
  data0_262144[(alu102+4098)] = buf0[9];
  data0_262144[(alu102+4099)] = buf0[13];
  data0_262144[(alu102+8192)] = buf0[2];
  data0_262144[(alu102+8193)] = buf0[6];
  data0_262144[(alu102+8194)] = buf0[10];
  data0_262144[(alu102+8195)] = buf0[14];
}`;

const E_8_64_8_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_64:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_262144:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_64:array<f32>;
@group(0) @binding(7)var<storage,read_write>data6_64:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 64 */
  var gidx1 = i32(gindex.y); /* 8 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<15u))+bitcast<i32>((bitcast<u32>(lidx0)<<12u))));
  var val0 = data1_262144[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_262144[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_262144[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_262144[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_64[alu4];
  var val5 = data3_64[alu4];
  var val6 = data4_262144[alu0];
  var val7 = data4_262144[alu1];
  var val8 = data4_262144[alu2];
  var val9 = data4_262144[alu3];
  var val10 = data5_64[alu4];
  var val11 = data6_64[alu4];
  var alu5 = (1/val5);
  var alu6 = (1/val11);
  var alu7 = (((val0-val4)*alu5)+((val6-val10)*alu6));
  var alu8 = (((val1-val4)*alu5)+((val7-val10)*alu6));
  var alu9 = (((val2-val4)*alu5)+((val8-val10)*alu6));
  var alu10 = (((val3-val4)*alu5)+((val9-val10)*alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  var alu14 = select(0.0f,alu10,(0.0f<alu10));
  data0_262144[alu0] = alu11;
  data0_262144[alu1] = alu12;
  data0_262144[alu2] = alu13;
  data0_262144[alu3] = alu14;
}`;

const r_16_8_2_16_4_4_4_64_3_3_3_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_110592:array<f32>;
@compute @workgroup_size(2,16,4) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 16 */
  var lidx0 = i32(lindex.x); /* 2 */
  var lidx1 = i32(lindex.y); /* 16 */
  var lidx2 = i32(lindex.z); /* 4 */
  var cast0 = bitcast<u32>(gidx0);
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<8u)));
  var alu1 = (bitcast<i32>((bitcast<u32>(lidx1)<<4u))+bitcast<i32>((bitcast<u32>(lidx2)<<2u)));
  var alu2 = (lidx1<15);
  var alu3 = (lidx2<3);
  var alu4 = (0<lidx1);
  var alu5 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (alu0+bitcast<i32>((bitcast<u32>(Lidx1)<<8u))+alu1+bitcast<i32>((bitcast<u32>(Lidx0)<<12u)));
      var alu23 = ((0<(gidx0+lidx0+Lidx1))&((bitcast<i32>((cast0<<1u))+lidx0+Lidx1)<17));
      var val0 = select(0.0f, data1_262144[(alu22+i32(-236))], (alu3&alu2&alu23));
      var alu24 = (alu2&alu23);
      var val1 = select(0.0f, data1_262144[(alu22+i32(-237))], alu24);
      var val2 = select(0.0f, data1_262144[(alu22+i32(-238))], alu24);
      var val3 = select(0.0f, data1_262144[(alu22+i32(-239))], alu24);
      var val4 = select(0.0f, data1_262144[(alu22+i32(-240))], alu24);
      var val5 = select(0.0f, data1_262144[(alu22+i32(-241))], (alu5&alu2&alu23));
      var val6 = select(0.0f, data1_262144[(alu22+i32(-252))], (alu3&alu23));
      var val7 = select(0.0f, data1_262144[(alu22+i32(-253))], alu23);
      var val8 = select(0.0f, data1_262144[(alu22+i32(-254))], alu23);
      var val9 = select(0.0f, data1_262144[(alu22+i32(-255))], alu23);
      var val10 = select(0.0f, data1_262144[(alu22+i32(-256))], alu23);
      var val11 = select(0.0f, data1_262144[(alu22+i32(-257))], (alu5&alu23));
      var val12 = select(0.0f, data1_262144[(alu22+i32(-268))], (alu3&alu4&alu23));
      var alu25 = (alu4&alu23);
      var val13 = select(0.0f, data1_262144[(alu22+i32(-269))], alu25);
      var val14 = select(0.0f, data1_262144[(alu22+i32(-270))], alu25);
      var val15 = select(0.0f, data1_262144[(alu22+i32(-271))], alu25);
      var val16 = select(0.0f, data1_262144[(alu22+i32(-272))], alu25);
      var val17 = select(0.0f, data1_262144[(alu22+i32(-273))], (alu5&alu4&alu23));
      var alu26 = ((Lidx0*27)+(Lidx1*9)+(gidx1*6912));
      var val18 = data2_110592[(alu26+1)];
      var val19 = data2_110592[(alu26+1728)];
      var val20 = data2_110592[(alu26+1729)];
      var val21 = data2_110592[(alu26+1730)];
      var val22 = data2_110592[(alu26+1731)];
      var val23 = data2_110592[(alu26+1732)];
      var val24 = data2_110592[(alu26+1733)];
      var val25 = data2_110592[(alu26+1734)];
      var val26 = data2_110592[(alu26+1735)];
      var val27 = data2_110592[(alu26+1736)];
      var val28 = data2_110592[(alu26+2)];
      var val29 = data2_110592[(alu26+3)];
      var val30 = data2_110592[(alu26+3456)];
      var val31 = data2_110592[(alu26+3457)];
      var val32 = data2_110592[(alu26+3458)];
      var val33 = data2_110592[(alu26+3459)];
      var val34 = data2_110592[(alu26+3460)];
      var val35 = data2_110592[(alu26+3461)];
      var val36 = data2_110592[(alu26+3462)];
      var val37 = data2_110592[(alu26+3463)];
      var val38 = data2_110592[(alu26+3464)];
      var val39 = data2_110592[(alu26+4)];
      var val40 = data2_110592[(alu26+5)];
      var val41 = data2_110592[(alu26+5184)];
      var val42 = data2_110592[(alu26+5185)];
      var val43 = data2_110592[(alu26+5186)];
      var val44 = data2_110592[(alu26+5187)];
      var val45 = data2_110592[(alu26+5188)];
      var val46 = data2_110592[(alu26+5189)];
      var val47 = data2_110592[(alu26+5190)];
      var val48 = data2_110592[(alu26+5191)];
      var val49 = data2_110592[(alu26+5192)];
      var val50 = data2_110592[(alu26+6)];
      var val51 = data2_110592[(alu26+7)];
      var val52 = data2_110592[(alu26+8)];
      var val53 = data2_110592[alu26];
      buf0[0] = (buf0[0]+(val17*val53)+(val16*val18)+(val15*val28)+(val11*val29)+(val10*val39)+(val9*val40)+(val5*val50)+(val4*val51)+(val3*val52));
      buf0[1] = (buf0[1]+(val17*val19)+(val16*val20)+(val15*val21)+(val11*val22)+(val10*val23)+(val9*val24)+(val5*val25)+(val4*val26)+(val3*val27));
      buf0[10] = (buf0[10]+(val15*val30)+(val14*val31)+(val13*val32)+(val9*val33)+(val8*val34)+(val7*val35)+(val3*val36)+(val2*val37)+(val1*val38));
      buf0[11] = (buf0[11]+(val15*val41)+(val14*val42)+(val13*val43)+(val9*val44)+(val8*val45)+(val7*val46)+(val3*val47)+(val2*val48)+(val1*val49));
      buf0[12] = (buf0[12]+(val14*val53)+(val13*val18)+(val12*val28)+(val8*val29)+(val7*val39)+(val6*val40)+(val2*val50)+(val1*val51)+(val0*val52));
      buf0[13] = (buf0[13]+(val14*val19)+(val13*val20)+(val12*val21)+(val8*val22)+(val7*val23)+(val6*val24)+(val2*val25)+(val1*val26)+(val0*val27));
      buf0[14] = (buf0[14]+(val14*val30)+(val13*val31)+(val12*val32)+(val8*val33)+(val7*val34)+(val6*val35)+(val2*val36)+(val1*val37)+(val0*val38));
      buf0[15] = (buf0[15]+(val14*val41)+(val13*val42)+(val12*val43)+(val8*val44)+(val7*val45)+(val6*val46)+(val2*val47)+(val1*val48)+(val0*val49));
      buf0[2] = (buf0[2]+(val17*val30)+(val16*val31)+(val15*val32)+(val11*val33)+(val10*val34)+(val9*val35)+(val5*val36)+(val4*val37)+(val3*val38));
      buf0[3] = (buf0[3]+(val17*val41)+(val16*val42)+(val15*val43)+(val11*val44)+(val10*val45)+(val9*val46)+(val5*val47)+(val4*val48)+(val3*val49));
      buf0[4] = (buf0[4]+(val16*val53)+(val15*val18)+(val14*val28)+(val10*val29)+(val9*val39)+(val8*val40)+(val4*val50)+(val3*val51)+(val2*val52));
      buf0[5] = (buf0[5]+(val16*val19)+(val15*val20)+(val14*val21)+(val10*val22)+(val9*val23)+(val8*val24)+(val4*val25)+(val3*val26)+(val2*val27));
      buf0[6] = (buf0[6]+(val16*val30)+(val15*val31)+(val14*val32)+(val10*val33)+(val9*val34)+(val8*val35)+(val4*val36)+(val3*val37)+(val2*val38));
      buf0[7] = (buf0[7]+(val16*val41)+(val15*val42)+(val14*val43)+(val10*val44)+(val9*val45)+(val8*val46)+(val4*val47)+(val3*val48)+(val2*val49));
      buf0[8] = (buf0[8]+(val15*val53)+(val14*val18)+(val13*val28)+(val9*val29)+(val8*val39)+(val7*val40)+(val3*val50)+(val2*val51)+(val1*val52));
      buf0[9] = (buf0[9]+(val15*val19)+(val14*val20)+(val13*val21)+(val9*val22)+(val8*val23)+(val7*val24)+(val3*val25)+(val2*val26)+(val1*val27));
    }
  }
  var alu45 = (alu0+alu1+bitcast<i32>((bitcast<u32>(gidx1)<<14u)));
  data0_262144[alu45] = buf0[0];
  data0_262144[(alu45+1)] = buf0[4];
  data0_262144[(alu45+12288)] = buf0[3];
  data0_262144[(alu45+12289)] = buf0[7];
  data0_262144[(alu45+12290)] = buf0[11];
  data0_262144[(alu45+12291)] = buf0[15];
  data0_262144[(alu45+2)] = buf0[8];
  data0_262144[(alu45+3)] = buf0[12];
  data0_262144[(alu45+4096)] = buf0[1];
  data0_262144[(alu45+4097)] = buf0[5];
  data0_262144[(alu45+4098)] = buf0[9];
  data0_262144[(alu45+4099)] = buf0[13];
  data0_262144[(alu45+8192)] = buf0[2];
  data0_262144[(alu45+8193)] = buf0[6];
  data0_262144[(alu45+8194)] = buf0[10];
  data0_262144[(alu45+8195)] = buf0[14];
}`;

const E_8_64_8_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_64:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_262144:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 64 */
  var gidx1 = i32(gindex.y); /* 8 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<15u))+bitcast<i32>((bitcast<u32>(lidx0)<<12u))));
  var val0 = data1_262144[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_262144[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_262144[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_262144[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_64[alu4];
  var val5 = data3_64[alu4];
  var val6 = data4_262144[alu0];
  var val7 = data4_262144[alu1];
  var val8 = data4_262144[alu2];
  var val9 = data4_262144[alu3];
  var alu5 = (1/val5);
  var alu6 = (((val0-val4)*alu5)+val6);
  var alu7 = (((val1-val4)*alu5)+val7);
  var alu8 = (((val2-val4)*alu5)+val8);
  var alu9 = (((val3-val4)*alu5)+val9);
  var alu10 = select(0.0f,alu6,(0.0f<alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  data0_262144[alu0] = alu10;
  data0_262144[alu1] = alu11;
  data0_262144[alu2] = alu12;
  data0_262144[alu3] = alu13;
}`;

const r_32_8_8_2_4_4_64_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_221184:array<f32>;
@compute @workgroup_size(8,8,2) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 8 */
  var lidx2 = i32(lindex.z); /* 2 */
  var cast0 = bitcast<u32>(lidx0);
  var cast1 = bitcast<u32>(lidx1);
  var cast2 = bitcast<i32>((cast1<<5u));
  var cast3 = bitcast<u32>(lidx2);
  var alu0 = (0<lidx1);
  var alu1 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var cast4 = bitcast<i32>((bitcast<u32>(Lidx0)<<12u));
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu18 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(Lidx1)<<8u)));
      var alu19 = (alu18+cast2+cast4);
      var alu20 = (0<(lidx0+Lidx1));
      var alu21 = (alu1&alu20);
      var val0 = select(0.0f, data1_262144[(alu19+i32(-233))], alu21);
      var val1 = select(0.0f, data1_262144[(alu19+i32(-249))], alu21);
      var val2 = select(0.0f, data1_262144[(alu19+i32(-265))], (alu1&alu0&alu20));
      var alu22 = (alu18+(cast2+bitcast<i32>((cast3<<3u)))+cast4);
      var val3 = select(0.0f, data1_262144[(alu22+i32(-233))], alu20);
      var val4 = select(0.0f, data1_262144[(alu22+i32(-234))], alu20);
      var val5 = select(0.0f, data1_262144[(alu22+i32(-235))], alu20);
      var val6 = select(0.0f, data1_262144[(alu22+i32(-236))], alu20);
      var val7 = select(0.0f, data1_262144[(alu22+i32(-237))], alu20);
      var val8 = select(0.0f, data1_262144[(alu22+i32(-238))], alu20);
      var val9 = select(0.0f, data1_262144[(alu22+i32(-239))], alu20);
      var val10 = select(0.0f, data1_262144[(alu22+i32(-240))], alu20);
      var val11 = select(0.0f, data1_262144[(alu22+i32(-249))], alu20);
      var val12 = select(0.0f, data1_262144[(alu22+i32(-250))], alu20);
      var val13 = select(0.0f, data1_262144[(alu22+i32(-251))], alu20);
      var val14 = select(0.0f, data1_262144[(alu22+i32(-252))], alu20);
      var val15 = select(0.0f, data1_262144[(alu22+i32(-253))], alu20);
      var val16 = select(0.0f, data1_262144[(alu22+i32(-254))], alu20);
      var val17 = select(0.0f, data1_262144[(alu22+i32(-255))], alu20);
      var val18 = select(0.0f, data1_262144[(alu22+i32(-256))], alu20);
      var alu23 = (alu0&alu20);
      var val19 = select(0.0f, data1_262144[(alu22+i32(-265))], alu23);
      var val20 = select(0.0f, data1_262144[(alu22+i32(-266))], alu23);
      var val21 = select(0.0f, data1_262144[(alu22+i32(-267))], alu23);
      var val22 = select(0.0f, data1_262144[(alu22+i32(-268))], alu23);
      var val23 = select(0.0f, data1_262144[(alu22+i32(-269))], alu23);
      var val24 = select(0.0f, data1_262144[(alu22+i32(-270))], alu23);
      var val25 = select(0.0f, data1_262144[(alu22+i32(-271))], alu23);
      var val26 = select(0.0f, data1_262144[(alu22+i32(-272))], alu23);
      var alu24 = ((Lidx0*27)+(Lidx1*9)+(gidx0*6912));
      var val27 = data2_221184[(alu24+1)];
      var val28 = data2_221184[(alu24+1728)];
      var val29 = data2_221184[(alu24+1729)];
      var val30 = data2_221184[(alu24+1730)];
      var val31 = data2_221184[(alu24+1731)];
      var val32 = data2_221184[(alu24+1732)];
      var val33 = data2_221184[(alu24+1733)];
      var val34 = data2_221184[(alu24+1734)];
      var val35 = data2_221184[(alu24+1735)];
      var val36 = data2_221184[(alu24+1736)];
      var val37 = data2_221184[(alu24+2)];
      var val38 = data2_221184[(alu24+3)];
      var val39 = data2_221184[(alu24+3456)];
      var val40 = data2_221184[(alu24+3457)];
      var val41 = data2_221184[(alu24+3458)];
      var val42 = data2_221184[(alu24+3459)];
      var val43 = data2_221184[(alu24+3460)];
      var val44 = data2_221184[(alu24+3461)];
      var val45 = data2_221184[(alu24+3462)];
      var val46 = data2_221184[(alu24+3463)];
      var val47 = data2_221184[(alu24+3464)];
      var val48 = data2_221184[(alu24+4)];
      var val49 = data2_221184[(alu24+5)];
      var val50 = data2_221184[(alu24+5184)];
      var val51 = data2_221184[(alu24+5185)];
      var val52 = data2_221184[(alu24+5186)];
      var val53 = data2_221184[(alu24+5187)];
      var val54 = data2_221184[(alu24+5188)];
      var val55 = data2_221184[(alu24+5189)];
      var val56 = data2_221184[(alu24+5190)];
      var val57 = data2_221184[(alu24+5191)];
      var val58 = data2_221184[(alu24+5192)];
      var val59 = data2_221184[(alu24+6)];
      var val60 = data2_221184[(alu24+7)];
      var val61 = data2_221184[(alu24+8)];
      var val62 = data2_221184[alu24];
      buf0[0] = (buf0[0]+(val2*val62)+(val26*val27)+(val25*val37)+(val1*val38)+(val18*val48)+(val17*val49)+(val0*val59)+(val10*val60)+(val9*val61));
      buf0[1] = (buf0[1]+(val2*val28)+(val26*val29)+(val25*val30)+(val1*val31)+(val18*val32)+(val17*val33)+(val0*val34)+(val10*val35)+(val9*val36));
      buf0[10] = (buf0[10]+(val23*val39)+(val22*val40)+(val21*val41)+(val15*val42)+(val14*val43)+(val13*val44)+(val7*val45)+(val6*val46)+(val5*val47));
      buf0[11] = (buf0[11]+(val23*val50)+(val22*val51)+(val21*val52)+(val15*val53)+(val14*val54)+(val13*val55)+(val7*val56)+(val6*val57)+(val5*val58));
      buf0[12] = (buf0[12]+(val21*val62)+(val20*val27)+(val19*val37)+(val13*val38)+(val12*val48)+(val11*val49)+(val5*val59)+(val4*val60)+(val3*val61));
      buf0[13] = (buf0[13]+(val21*val28)+(val20*val29)+(val19*val30)+(val13*val31)+(val12*val32)+(val11*val33)+(val5*val34)+(val4*val35)+(val3*val36));
      buf0[14] = (buf0[14]+(val21*val39)+(val20*val40)+(val19*val41)+(val13*val42)+(val12*val43)+(val11*val44)+(val5*val45)+(val4*val46)+(val3*val47));
      buf0[15] = (buf0[15]+(val21*val50)+(val20*val51)+(val19*val52)+(val13*val53)+(val12*val54)+(val11*val55)+(val5*val56)+(val4*val57)+(val3*val58));
      buf0[2] = (buf0[2]+(val2*val39)+(val26*val40)+(val25*val41)+(val1*val42)+(val18*val43)+(val17*val44)+(val0*val45)+(val10*val46)+(val9*val47));
      buf0[3] = (buf0[3]+(val2*val50)+(val26*val51)+(val25*val52)+(val1*val53)+(val18*val54)+(val17*val55)+(val0*val56)+(val10*val57)+(val9*val58));
      buf0[4] = (buf0[4]+(val25*val62)+(val24*val27)+(val23*val37)+(val17*val38)+(val16*val48)+(val15*val49)+(val9*val59)+(val8*val60)+(val7*val61));
      buf0[5] = (buf0[5]+(val25*val28)+(val24*val29)+(val23*val30)+(val17*val31)+(val16*val32)+(val15*val33)+(val9*val34)+(val8*val35)+(val7*val36));
      buf0[6] = (buf0[6]+(val25*val39)+(val24*val40)+(val23*val41)+(val17*val42)+(val16*val43)+(val15*val44)+(val9*val45)+(val8*val46)+(val7*val47));
      buf0[7] = (buf0[7]+(val25*val50)+(val24*val51)+(val23*val52)+(val17*val53)+(val16*val54)+(val15*val55)+(val9*val56)+(val8*val57)+(val7*val58));
      buf0[8] = (buf0[8]+(val23*val62)+(val22*val27)+(val21*val37)+(val15*val38)+(val14*val48)+(val13*val49)+(val7*val59)+(val6*val60)+(val5*val61));
      buf0[9] = (buf0[9]+(val23*val28)+(val22*val29)+(val21*val30)+(val15*val31)+(val14*val32)+(val13*val33)+(val7*val34)+(val6*val35)+(val5*val36));
    }
  }
  var alu43 = (bitcast<i32>((cast1<<3u))+bitcast<i32>((cast3<<2u))+bitcast<i32>((cast0<<6u))+bitcast<i32>((bitcast<u32>(gidx0)<<11u)));
  data0_65536[alu43] = buf0[0];
  data0_65536[(alu43+1)] = buf0[4];
  data0_65536[(alu43+1024)] = buf0[2];
  data0_65536[(alu43+1025)] = buf0[6];
  data0_65536[(alu43+1026)] = buf0[10];
  data0_65536[(alu43+1027)] = buf0[14];
  data0_65536[(alu43+1536)] = buf0[3];
  data0_65536[(alu43+1537)] = buf0[7];
  data0_65536[(alu43+1538)] = buf0[11];
  data0_65536[(alu43+1539)] = buf0[15];
  data0_65536[(alu43+2)] = buf0[8];
  data0_65536[(alu43+3)] = buf0[12];
  data0_65536[(alu43+512)] = buf0[1];
  data0_65536[(alu43+513)] = buf0[5];
  data0_65536[(alu43+514)] = buf0[9];
  data0_65536[(alu43+515)] = buf0[13];
}`;

const r_32_8_8_2_4_4_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8192:array<f32>;
@compute @workgroup_size(8,8,2) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 8 */
  var lidx2 = i32(lindex.z); /* 2 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx0);
  var cast2 = bitcast<u32>(lidx1);
  var cast3 = bitcast<u32>(lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var cast4 = bitcast<u32>(Lidx0);
    var alu16 = (bitcast<i32>((cast2<<5u))+bitcast<i32>((cast3<<3u))+bitcast<i32>((cast1<<9u))+bitcast<i32>((cast4<<14u)));
    var val0 = data1_262144[alu16];
    var val1 = data1_262144[(alu16+12288)];
    var val2 = data1_262144[(alu16+12290)];
    var val3 = data1_262144[(alu16+12292)];
    var val4 = data1_262144[(alu16+12294)];
    var val5 = data1_262144[(alu16+2)];
    var val6 = data1_262144[(alu16+4)];
    var val7 = data1_262144[(alu16+4096)];
    var val8 = data1_262144[(alu16+4098)];
    var val9 = data1_262144[(alu16+4100)];
    var val10 = data1_262144[(alu16+4102)];
    var val11 = data1_262144[(alu16+6)];
    var val12 = data1_262144[(alu16+8192)];
    var val13 = data1_262144[(alu16+8194)];
    var val14 = data1_262144[(alu16+8196)];
    var val15 = data1_262144[(alu16+8198)];
    var alu17 = (bitcast<i32>((cast0<<8u))+bitcast<i32>((cast4<<2u)));
    var val16 = data2_8192[alu17];
    var val17 = data2_8192[(alu17+1)];
    var val18 = data2_8192[(alu17+128)];
    var val19 = data2_8192[(alu17+129)];
    var val20 = data2_8192[(alu17+130)];
    var val21 = data2_8192[(alu17+131)];
    var val22 = data2_8192[(alu17+192)];
    var val23 = data2_8192[(alu17+193)];
    var val24 = data2_8192[(alu17+194)];
    var val25 = data2_8192[(alu17+195)];
    var val26 = data2_8192[(alu17+2)];
    var val27 = data2_8192[(alu17+3)];
    var val28 = data2_8192[(alu17+64)];
    var val29 = data2_8192[(alu17+65)];
    var val30 = data2_8192[(alu17+66)];
    var val31 = data2_8192[(alu17+67)];
    buf0[0] = (buf0[0]+(val0*val16)+(val7*val17)+(val12*val26)+(val1*val27));
    buf0[1] = (buf0[1]+(val0*val28)+(val7*val29)+(val12*val30)+(val1*val31));
    buf0[10] = (buf0[10]+(val6*val18)+(val9*val19)+(val14*val20)+(val3*val21));
    buf0[11] = (buf0[11]+(val6*val22)+(val9*val23)+(val14*val24)+(val3*val25));
    buf0[12] = (buf0[12]+(val11*val16)+(val10*val17)+(val15*val26)+(val4*val27));
    buf0[13] = (buf0[13]+(val11*val28)+(val10*val29)+(val15*val30)+(val4*val31));
    buf0[14] = (buf0[14]+(val11*val18)+(val10*val19)+(val15*val20)+(val4*val21));
    buf0[15] = (buf0[15]+(val11*val22)+(val10*val23)+(val15*val24)+(val4*val25));
    buf0[2] = (buf0[2]+(val0*val18)+(val7*val19)+(val12*val20)+(val1*val21));
    buf0[3] = (buf0[3]+(val0*val22)+(val7*val23)+(val12*val24)+(val1*val25));
    buf0[4] = (buf0[4]+(val5*val16)+(val8*val17)+(val13*val26)+(val2*val27));
    buf0[5] = (buf0[5]+(val5*val28)+(val8*val29)+(val13*val30)+(val2*val31));
    buf0[6] = (buf0[6]+(val5*val18)+(val8*val19)+(val13*val20)+(val2*val21));
    buf0[7] = (buf0[7]+(val5*val22)+(val8*val23)+(val13*val24)+(val2*val25));
    buf0[8] = (buf0[8]+(val6*val16)+(val9*val17)+(val14*val26)+(val3*val27));
    buf0[9] = (buf0[9]+(val6*val28)+(val9*val29)+(val14*val30)+(val3*val31));
  }
  var alu35 = (bitcast<i32>((cast2<<3u))+bitcast<i32>((cast3<<2u))+bitcast<i32>((cast1<<6u))+bitcast<i32>((cast0<<11u)));
  data0_65536[alu35] = buf0[0];
  data0_65536[(alu35+1)] = buf0[4];
  data0_65536[(alu35+1024)] = buf0[2];
  data0_65536[(alu35+1025)] = buf0[6];
  data0_65536[(alu35+1026)] = buf0[10];
  data0_65536[(alu35+1027)] = buf0[14];
  data0_65536[(alu35+1536)] = buf0[3];
  data0_65536[(alu35+1537)] = buf0[7];
  data0_65536[(alu35+1538)] = buf0[11];
  data0_65536[(alu35+1539)] = buf0[15];
  data0_65536[(alu35+2)] = buf0[8];
  data0_65536[(alu35+3)] = buf0[12];
  data0_65536[(alu35+512)] = buf0[1];
  data0_65536[(alu35+513)] = buf0[5];
  data0_65536[(alu35+514)] = buf0[9];
  data0_65536[(alu35+515)] = buf0[13];
}`;

const r_128_16_32 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_128:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 128 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val0 = data1_65536[(bitcast<i32>((bitcast<u32>(lidx0)<<5u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<9u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val1 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_128[gidx0] = (buf1[0]*0.001953125f);
  }
}`;

const r_128_16_32_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_128:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_128:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 128 */
  var val0 = data2_128[gidx0];
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val1 = data1_65536[(bitcast<i32>((bitcast<u32>(lidx0)<<5u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<9u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_128[gidx0] = sqrt(((buf1[0]*0.001953125f)+9.999999747378752e-06f));
  }
}`;

const r_32_8_8_2_4_4_128_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_128:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_128:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_442368:array<f32>;
@compute @workgroup_size(8,8,2) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 8 */
  var lidx2 = i32(lindex.z); /* 2 */
  var cast0 = bitcast<i32>((bitcast<u32>(lidx0)<<6u));
  var cast1 = bitcast<i32>((bitcast<u32>(lidx1)<<3u));
  var alu0 = (cast1+bitcast<i32>((bitcast<u32>(lidx2)<<2u)));
  var alu1 = (lidx1<7);
  var alu2 = (lidx2<1);
  var alu3 = (0<lidx1);
  var alu4 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 128; Lidx0++) {
    var val0 = data2_128[Lidx0];
    var val1 = data3_128[Lidx0];
    var cast2 = bitcast<i32>((bitcast<u32>(Lidx0)<<9u));
    var alu21 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (cast0+bitcast<i32>((bitcast<u32>(Lidx1)<<6u)));
      var alu23 = (alu22+cast1+cast2);
      var alu24 = (lidx0+Lidx1);
      var alu25 = ((0<alu24)&(alu24<9));
      var val2 = select(0.0f, data1_65536[(alu23+i32(-52))], (alu2&alu1&alu25));
      var val3 = select(0.0f, data1_65536[(alu23+i32(-53))], (alu4&alu1&alu25));
      var val4 = select(0.0f, data1_65536[(alu23+i32(-60))], (alu2&alu25));
      var val5 = select(0.0f, data1_65536[(alu23+i32(-61))], (alu4&alu25));
      var val6 = select(0.0f, data1_65536[(alu23+i32(-68))], (alu2&alu3&alu25));
      var val7 = select(0.0f, data1_65536[(alu23+i32(-69))], (alu4&alu3&alu25));
      var alu26 = (alu22+alu0+cast2);
      var alu27 = (alu1&alu25);
      var val8 = select(0.0f, data1_65536[(alu26+i32(-53))], alu27);
      var val9 = select(0.0f, data1_65536[(alu26+i32(-54))], alu27);
      var val10 = select(0.0f, data1_65536[(alu26+i32(-55))], alu27);
      var val11 = select(0.0f, data1_65536[(alu26+i32(-56))], alu27);
      var val12 = select(0.0f, data1_65536[(alu26+i32(-61))], alu25);
      var val13 = select(0.0f, data1_65536[(alu26+i32(-62))], alu25);
      var val14 = select(0.0f, data1_65536[(alu26+i32(-63))], alu25);
      var val15 = select(0.0f, data1_65536[(alu26+i32(-64))], alu25);
      var alu28 = (alu3&alu25);
      var val16 = select(0.0f, data1_65536[(alu26+i32(-69))], alu28);
      var val17 = select(0.0f, data1_65536[(alu26+i32(-70))], alu28);
      var val18 = select(0.0f, data1_65536[(alu26+i32(-71))], alu28);
      var val19 = select(0.0f, data1_65536[(alu26+i32(-72))], alu28);
      var alu29 = ((Lidx0*27)+(Lidx1*9)+(gidx0*13824));
      var val20 = data4_442368[(alu29+1)];
      var val21 = data4_442368[(alu29+10368)];
      var val22 = data4_442368[(alu29+10369)];
      var val23 = data4_442368[(alu29+10370)];
      var val24 = data4_442368[(alu29+10371)];
      var val25 = data4_442368[(alu29+10372)];
      var val26 = data4_442368[(alu29+10373)];
      var val27 = data4_442368[(alu29+10374)];
      var val28 = data4_442368[(alu29+10375)];
      var val29 = data4_442368[(alu29+10376)];
      var val30 = data4_442368[(alu29+2)];
      var val31 = data4_442368[(alu29+3)];
      var val32 = data4_442368[(alu29+3456)];
      var val33 = data4_442368[(alu29+3457)];
      var val34 = data4_442368[(alu29+3458)];
      var val35 = data4_442368[(alu29+3459)];
      var val36 = data4_442368[(alu29+3460)];
      var val37 = data4_442368[(alu29+3461)];
      var val38 = data4_442368[(alu29+3462)];
      var val39 = data4_442368[(alu29+3463)];
      var val40 = data4_442368[(alu29+3464)];
      var val41 = data4_442368[(alu29+4)];
      var val42 = data4_442368[(alu29+5)];
      var val43 = data4_442368[(alu29+6)];
      var val44 = data4_442368[(alu29+6912)];
      var val45 = data4_442368[(alu29+6913)];
      var val46 = data4_442368[(alu29+6914)];
      var val47 = data4_442368[(alu29+6915)];
      var val48 = data4_442368[(alu29+6916)];
      var val49 = data4_442368[(alu29+6917)];
      var val50 = data4_442368[(alu29+6918)];
      var val51 = data4_442368[(alu29+6919)];
      var val52 = data4_442368[(alu29+6920)];
      var val53 = data4_442368[(alu29+7)];
      var val54 = data4_442368[(alu29+8)];
      var val55 = data4_442368[alu29];
      var alu30 = ((val7-val0)*alu21);
      var alu31 = ((val19-val0)*alu21);
      var alu32 = (alu25&alu3);
      var alu33 = select(0.0f,alu31,(0.0f<alu31));
      var alu34 = select(0.0f,alu33,alu32);
      var alu35 = select(0.0f,alu30,(0.0f<alu30));
      var alu36 = select(0.0f,alu35,(alu32&alu4));
      var alu37 = ((val18-val0)*alu21);
      var alu38 = select(0.0f,alu37,(0.0f<alu37));
      var alu39 = select(0.0f,alu38,alu32);
      var alu40 = ((val5-val0)*alu21);
      var alu41 = select(0.0f,alu40,(0.0f<alu40));
      var alu42 = select(0.0f,alu41,(alu25&alu4));
      var alu43 = ((val15-val0)*alu21);
      var alu44 = select(0.0f,alu43,(0.0f<alu43));
      var alu45 = select(0.0f,alu44,alu25);
      var alu46 = ((val14-val0)*alu21);
      var alu47 = select(0.0f,alu46,(0.0f<alu46));
      var alu48 = select(0.0f,alu47,alu25);
      var alu49 = ((val3-val0)*alu21);
      var alu50 = (alu25&alu1);
      var alu51 = select(0.0f,alu49,(0.0f<alu49));
      var alu52 = select(0.0f,alu51,(alu50&alu4));
      var alu53 = ((val11-val0)*alu21);
      var alu54 = select(0.0f,alu53,(0.0f<alu53));
      var alu55 = select(0.0f,alu54,alu50);
      var alu56 = ((val10-val0)*alu21);
      var alu57 = select(0.0f,alu56,(0.0f<alu56));
      var alu58 = select(0.0f,alu57,alu50);
      var alu59 = ((val17-val0)*alu21);
      var alu60 = select(0.0f,alu59,(0.0f<alu59));
      var alu61 = select(0.0f,alu60,alu32);
      var alu62 = ((val16-val0)*alu21);
      var alu63 = select(0.0f,alu62,(0.0f<alu62));
      var alu64 = select(0.0f,alu63,alu32);
      var alu65 = ((val13-val0)*alu21);
      var alu66 = select(0.0f,alu65,(0.0f<alu65));
      var alu67 = select(0.0f,alu66,alu25);
      var alu68 = ((val12-val0)*alu21);
      var alu69 = select(0.0f,alu68,(0.0f<alu68));
      var alu70 = select(0.0f,alu69,alu25);
      var alu71 = ((val9-val0)*alu21);
      var alu72 = select(0.0f,alu71,(0.0f<alu71));
      var alu73 = select(0.0f,alu72,alu50);
      var alu74 = ((val8-val0)*alu21);
      var alu75 = select(0.0f,alu74,(0.0f<alu74));
      var alu76 = select(0.0f,alu75,alu50);
      var alu77 = ((val6-val0)*alu21);
      var alu78 = select(0.0f,alu77,(0.0f<alu77));
      var alu79 = select(0.0f,alu78,(alu32&alu2));
      var alu80 = ((val4-val0)*alu21);
      var alu81 = select(0.0f,alu80,(0.0f<alu80));
      var alu82 = select(0.0f,alu81,(alu25&alu2));
      var alu83 = ((val2-val0)*alu21);
      var alu84 = select(0.0f,alu83,(0.0f<alu83));
      var alu85 = select(0.0f,alu84,(alu50&alu2));
      buf0[0] = (buf0[0]+(alu36*val55)+(alu34*val20)+(alu39*val30)+(alu42*val31)+(alu45*val41)+(alu48*val42)+(alu52*val43)+(alu55*val53)+(alu58*val54));
      buf0[1] = (buf0[1]+(alu36*val32)+(alu34*val33)+(alu39*val34)+(alu42*val35)+(alu45*val36)+(alu48*val37)+(alu52*val38)+(alu55*val39)+(alu58*val40));
      buf0[10] = (buf0[10]+(alu39*val44)+(alu61*val45)+(alu64*val46)+(alu48*val47)+(alu67*val48)+(alu70*val49)+(alu58*val50)+(alu73*val51)+(alu76*val52));
      buf0[11] = (buf0[11]+(alu39*val21)+(alu61*val22)+(alu64*val23)+(alu48*val24)+(alu67*val25)+(alu70*val26)+(alu58*val27)+(alu73*val28)+(alu76*val29));
      buf0[12] = (buf0[12]+(alu61*val55)+(alu64*val20)+(alu79*val30)+(alu67*val31)+(alu70*val41)+(alu82*val42)+(alu73*val43)+(alu76*val53)+(alu85*val54));
      buf0[13] = (buf0[13]+(alu61*val32)+(alu64*val33)+(alu79*val34)+(alu67*val35)+(alu70*val36)+(alu82*val37)+(alu73*val38)+(alu76*val39)+(alu85*val40));
      buf0[14] = (buf0[14]+(alu61*val44)+(alu64*val45)+(alu79*val46)+(alu67*val47)+(alu70*val48)+(alu82*val49)+(alu73*val50)+(alu76*val51)+(alu85*val52));
      buf0[15] = (buf0[15]+(alu61*val21)+(alu64*val22)+(alu79*val23)+(alu67*val24)+(alu70*val25)+(alu82*val26)+(alu73*val27)+(alu76*val28)+(alu85*val29));
      buf0[2] = (buf0[2]+(alu36*val44)+(alu34*val45)+(alu39*val46)+(alu42*val47)+(alu45*val48)+(alu48*val49)+(alu52*val50)+(alu55*val51)+(alu58*val52));
      buf0[3] = (buf0[3]+(alu36*val21)+(alu34*val22)+(alu39*val23)+(alu42*val24)+(alu45*val25)+(alu48*val26)+(alu52*val27)+(alu55*val28)+(alu58*val29));
      buf0[4] = (buf0[4]+(alu34*val55)+(alu39*val20)+(alu61*val30)+(alu45*val31)+(alu48*val41)+(alu67*val42)+(alu55*val43)+(alu58*val53)+(alu73*val54));
      buf0[5] = (buf0[5]+(alu34*val32)+(alu39*val33)+(alu61*val34)+(alu45*val35)+(alu48*val36)+(alu67*val37)+(alu55*val38)+(alu58*val39)+(alu73*val40));
      buf0[6] = (buf0[6]+(alu34*val44)+(alu39*val45)+(alu61*val46)+(alu45*val47)+(alu48*val48)+(alu67*val49)+(alu55*val50)+(alu58*val51)+(alu73*val52));
      buf0[7] = (buf0[7]+(alu34*val21)+(alu39*val22)+(alu61*val23)+(alu45*val24)+(alu48*val25)+(alu67*val26)+(alu55*val27)+(alu58*val28)+(alu73*val29));
      buf0[8] = (buf0[8]+(alu39*val55)+(alu61*val20)+(alu64*val30)+(alu48*val31)+(alu67*val41)+(alu70*val42)+(alu58*val43)+(alu73*val53)+(alu76*val54));
      buf0[9] = (buf0[9]+(alu39*val32)+(alu61*val33)+(alu64*val34)+(alu48*val35)+(alu67*val36)+(alu70*val37)+(alu58*val38)+(alu73*val39)+(alu76*val40));
    }
  }
  var alu104 = (alu0+cast0+bitcast<i32>((bitcast<u32>(gidx0)<<11u)));
  data0_65536[alu104] = buf0[0];
  data0_65536[(alu104+1)] = buf0[4];
  data0_65536[(alu104+1024)] = buf0[2];
  data0_65536[(alu104+1025)] = buf0[6];
  data0_65536[(alu104+1026)] = buf0[10];
  data0_65536[(alu104+1027)] = buf0[14];
  data0_65536[(alu104+1536)] = buf0[3];
  data0_65536[(alu104+1537)] = buf0[7];
  data0_65536[(alu104+1538)] = buf0[11];
  data0_65536[(alu104+1539)] = buf0[15];
  data0_65536[(alu104+2)] = buf0[8];
  data0_65536[(alu104+3)] = buf0[12];
  data0_65536[(alu104+512)] = buf0[1];
  data0_65536[(alu104+513)] = buf0[5];
  data0_65536[(alu104+514)] = buf0[9];
  data0_65536[(alu104+515)] = buf0[13];
}`;

const E_16_8_8_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_128:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_128:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_65536:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_128:array<f32>;
@group(0) @binding(7)var<storage,read_write>data6_128:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 16 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<12u))+bitcast<i32>((bitcast<u32>(lidx0)<<9u))));
  var val0 = data1_65536[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_65536[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_65536[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_65536[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_128[alu4];
  var val5 = data3_128[alu4];
  var val6 = data4_65536[alu0];
  var val7 = data4_65536[alu1];
  var val8 = data4_65536[alu2];
  var val9 = data4_65536[alu3];
  var val10 = data5_128[alu4];
  var val11 = data6_128[alu4];
  var alu5 = (1/val5);
  var alu6 = (1/val11);
  var alu7 = (((val0-val4)*alu5)+((val6-val10)*alu6));
  var alu8 = (((val1-val4)*alu5)+((val7-val10)*alu6));
  var alu9 = (((val2-val4)*alu5)+((val8-val10)*alu6));
  var alu10 = (((val3-val4)*alu5)+((val9-val10)*alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  var alu14 = select(0.0f,alu10,(0.0f<alu10));
  data0_65536[alu0] = alu11;
  data0_65536[alu1] = alu12;
  data0_65536[alu2] = alu13;
  data0_65536[alu3] = alu14;
}`;

const r_32_8_8_2_4_4_128_3_3_3_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_442368:array<f32>;
@compute @workgroup_size(8,8,2) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 8 */
  var lidx2 = i32(lindex.z); /* 2 */
  var cast0 = bitcast<i32>((bitcast<u32>(lidx0)<<6u));
  var cast1 = bitcast<i32>((bitcast<u32>(lidx1)<<3u));
  var alu0 = (cast1+bitcast<i32>((bitcast<u32>(lidx2)<<2u)));
  var alu1 = (lidx1<7);
  var alu2 = (lidx2<1);
  var alu3 = (0<lidx1);
  var alu4 = (0<lidx2);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 128; Lidx0++) {
    var cast2 = bitcast<i32>((bitcast<u32>(Lidx0)<<9u));
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu21 = (cast0+bitcast<i32>((bitcast<u32>(Lidx1)<<6u)));
      var alu22 = (alu21+cast1+cast2);
      var alu23 = (lidx0+Lidx1);
      var alu24 = ((0<alu23)&(alu23<9));
      var val0 = select(0.0f, data1_65536[(alu22+i32(-52))], (alu2&alu1&alu24));
      var val1 = select(0.0f, data1_65536[(alu22+i32(-53))], (alu4&alu1&alu24));
      var val2 = select(0.0f, data1_65536[(alu22+i32(-60))], (alu2&alu24));
      var val3 = select(0.0f, data1_65536[(alu22+i32(-61))], (alu4&alu24));
      var val4 = select(0.0f, data1_65536[(alu22+i32(-68))], (alu2&alu3&alu24));
      var val5 = select(0.0f, data1_65536[(alu22+i32(-69))], (alu4&alu3&alu24));
      var alu25 = (alu21+alu0+cast2);
      var alu26 = (alu1&alu24);
      var val6 = select(0.0f, data1_65536[(alu25+i32(-53))], alu26);
      var val7 = select(0.0f, data1_65536[(alu25+i32(-54))], alu26);
      var val8 = select(0.0f, data1_65536[(alu25+i32(-55))], alu26);
      var val9 = select(0.0f, data1_65536[(alu25+i32(-56))], alu26);
      var val10 = select(0.0f, data1_65536[(alu25+i32(-61))], alu24);
      var val11 = select(0.0f, data1_65536[(alu25+i32(-62))], alu24);
      var val12 = select(0.0f, data1_65536[(alu25+i32(-63))], alu24);
      var val13 = select(0.0f, data1_65536[(alu25+i32(-64))], alu24);
      var alu27 = (alu3&alu24);
      var val14 = select(0.0f, data1_65536[(alu25+i32(-69))], alu27);
      var val15 = select(0.0f, data1_65536[(alu25+i32(-70))], alu27);
      var val16 = select(0.0f, data1_65536[(alu25+i32(-71))], alu27);
      var val17 = select(0.0f, data1_65536[(alu25+i32(-72))], alu27);
      var alu28 = ((Lidx0*27)+(Lidx1*9)+(gidx0*13824));
      var val18 = data2_442368[(alu28+1)];
      var val19 = data2_442368[(alu28+10368)];
      var val20 = data2_442368[(alu28+10369)];
      var val21 = data2_442368[(alu28+10370)];
      var val22 = data2_442368[(alu28+10371)];
      var val23 = data2_442368[(alu28+10372)];
      var val24 = data2_442368[(alu28+10373)];
      var val25 = data2_442368[(alu28+10374)];
      var val26 = data2_442368[(alu28+10375)];
      var val27 = data2_442368[(alu28+10376)];
      var val28 = data2_442368[(alu28+2)];
      var val29 = data2_442368[(alu28+3)];
      var val30 = data2_442368[(alu28+3456)];
      var val31 = data2_442368[(alu28+3457)];
      var val32 = data2_442368[(alu28+3458)];
      var val33 = data2_442368[(alu28+3459)];
      var val34 = data2_442368[(alu28+3460)];
      var val35 = data2_442368[(alu28+3461)];
      var val36 = data2_442368[(alu28+3462)];
      var val37 = data2_442368[(alu28+3463)];
      var val38 = data2_442368[(alu28+3464)];
      var val39 = data2_442368[(alu28+4)];
      var val40 = data2_442368[(alu28+5)];
      var val41 = data2_442368[(alu28+6)];
      var val42 = data2_442368[(alu28+6912)];
      var val43 = data2_442368[(alu28+6913)];
      var val44 = data2_442368[(alu28+6914)];
      var val45 = data2_442368[(alu28+6915)];
      var val46 = data2_442368[(alu28+6916)];
      var val47 = data2_442368[(alu28+6917)];
      var val48 = data2_442368[(alu28+6918)];
      var val49 = data2_442368[(alu28+6919)];
      var val50 = data2_442368[(alu28+6920)];
      var val51 = data2_442368[(alu28+7)];
      var val52 = data2_442368[(alu28+8)];
      var val53 = data2_442368[alu28];
      buf0[0] = (buf0[0]+(val5*val53)+(val17*val18)+(val16*val28)+(val3*val29)+(val13*val39)+(val12*val40)+(val1*val41)+(val9*val51)+(val8*val52));
      buf0[1] = (buf0[1]+(val5*val30)+(val17*val31)+(val16*val32)+(val3*val33)+(val13*val34)+(val12*val35)+(val1*val36)+(val9*val37)+(val8*val38));
      buf0[10] = (buf0[10]+(val16*val42)+(val15*val43)+(val14*val44)+(val12*val45)+(val11*val46)+(val10*val47)+(val8*val48)+(val7*val49)+(val6*val50));
      buf0[11] = (buf0[11]+(val16*val19)+(val15*val20)+(val14*val21)+(val12*val22)+(val11*val23)+(val10*val24)+(val8*val25)+(val7*val26)+(val6*val27));
      buf0[12] = (buf0[12]+(val15*val53)+(val14*val18)+(val4*val28)+(val11*val29)+(val10*val39)+(val2*val40)+(val7*val41)+(val6*val51)+(val0*val52));
      buf0[13] = (buf0[13]+(val15*val30)+(val14*val31)+(val4*val32)+(val11*val33)+(val10*val34)+(val2*val35)+(val7*val36)+(val6*val37)+(val0*val38));
      buf0[14] = (buf0[14]+(val15*val42)+(val14*val43)+(val4*val44)+(val11*val45)+(val10*val46)+(val2*val47)+(val7*val48)+(val6*val49)+(val0*val50));
      buf0[15] = (buf0[15]+(val15*val19)+(val14*val20)+(val4*val21)+(val11*val22)+(val10*val23)+(val2*val24)+(val7*val25)+(val6*val26)+(val0*val27));
      buf0[2] = (buf0[2]+(val5*val42)+(val17*val43)+(val16*val44)+(val3*val45)+(val13*val46)+(val12*val47)+(val1*val48)+(val9*val49)+(val8*val50));
      buf0[3] = (buf0[3]+(val5*val19)+(val17*val20)+(val16*val21)+(val3*val22)+(val13*val23)+(val12*val24)+(val1*val25)+(val9*val26)+(val8*val27));
      buf0[4] = (buf0[4]+(val17*val53)+(val16*val18)+(val15*val28)+(val13*val29)+(val12*val39)+(val11*val40)+(val9*val41)+(val8*val51)+(val7*val52));
      buf0[5] = (buf0[5]+(val17*val30)+(val16*val31)+(val15*val32)+(val13*val33)+(val12*val34)+(val11*val35)+(val9*val36)+(val8*val37)+(val7*val38));
      buf0[6] = (buf0[6]+(val17*val42)+(val16*val43)+(val15*val44)+(val13*val45)+(val12*val46)+(val11*val47)+(val9*val48)+(val8*val49)+(val7*val50));
      buf0[7] = (buf0[7]+(val17*val19)+(val16*val20)+(val15*val21)+(val13*val22)+(val12*val23)+(val11*val24)+(val9*val25)+(val8*val26)+(val7*val27));
      buf0[8] = (buf0[8]+(val16*val53)+(val15*val18)+(val14*val28)+(val12*val29)+(val11*val39)+(val10*val40)+(val8*val41)+(val7*val51)+(val6*val52));
      buf0[9] = (buf0[9]+(val16*val30)+(val15*val31)+(val14*val32)+(val12*val33)+(val11*val34)+(val10*val35)+(val8*val36)+(val7*val37)+(val6*val38));
    }
  }
  var alu47 = (alu0+cast0+bitcast<i32>((bitcast<u32>(gidx0)<<11u)));
  data0_65536[alu47] = buf0[0];
  data0_65536[(alu47+1)] = buf0[4];
  data0_65536[(alu47+1024)] = buf0[2];
  data0_65536[(alu47+1025)] = buf0[6];
  data0_65536[(alu47+1026)] = buf0[10];
  data0_65536[(alu47+1027)] = buf0[14];
  data0_65536[(alu47+1536)] = buf0[3];
  data0_65536[(alu47+1537)] = buf0[7];
  data0_65536[(alu47+1538)] = buf0[11];
  data0_65536[(alu47+1539)] = buf0[15];
  data0_65536[(alu47+2)] = buf0[8];
  data0_65536[(alu47+3)] = buf0[12];
  data0_65536[(alu47+512)] = buf0[1];
  data0_65536[(alu47+513)] = buf0[5];
  data0_65536[(alu47+514)] = buf0[9];
  data0_65536[(alu47+515)] = buf0[13];
}`;

const E_16_8_8_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_128:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_128:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_65536:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 16 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<12u))+bitcast<i32>((bitcast<u32>(lidx0)<<9u))));
  var val0 = data1_65536[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_65536[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_65536[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_65536[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_128[alu4];
  var val5 = data3_128[alu4];
  var val6 = data4_65536[alu0];
  var val7 = data4_65536[alu1];
  var val8 = data4_65536[alu2];
  var val9 = data4_65536[alu3];
  var alu5 = (1/val5);
  var alu6 = (((val0-val4)*alu5)+val6);
  var alu7 = (((val1-val4)*alu5)+val7);
  var alu8 = (((val2-val4)*alu5)+val8);
  var alu9 = (((val3-val4)*alu5)+val9);
  var alu10 = select(0.0f,alu6,(0.0f<alu6));
  var alu11 = select(0.0f,alu7,(0.0f<alu7));
  var alu12 = select(0.0f,alu8,(0.0f<alu8));
  var alu13 = select(0.0f,alu9,(0.0f<alu9));
  data0_65536[alu0] = alu10;
  data0_65536[alu1] = alu11;
  data0_65536[alu2] = alu12;
  data0_65536[alu3] = alu13;
}`;

const r_8_8_16_4_4_32_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16384:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_4096:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(lidx0);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var cast1 = bitcast<u32>(Lidx0);
    var alu17 = (alu0+bitcast<i32>((cast1<<11u)));
    var val0 = data1_65536[alu17];
    var val1 = data1_65536[(alu17+1)];
    var val2 = data1_65536[(alu17+1024)];
    var val3 = data1_65536[(alu17+1025)];
    var val4 = data1_65536[(alu17+1026)];
    var val5 = data1_65536[(alu17+1027)];
    var val6 = data1_65536[(alu17+1536)];
    var val7 = data1_65536[(alu17+1537)];
    var val8 = data1_65536[(alu17+1538)];
    var val9 = data1_65536[(alu17+1539)];
    var val10 = data1_65536[(alu17+2)];
    var val11 = data1_65536[(alu17+3)];
    var val12 = data1_65536[(alu17+512)];
    var val13 = data1_65536[(alu17+513)];
    var val14 = data1_65536[(alu17+514)];
    var val15 = data1_65536[(alu17+515)];
    var alu18 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((cast1<<2u)));
    var val16 = data2_4096[alu18];
    var val17 = data2_4096[(alu18+1)];
    var val18 = data2_4096[(alu18+128)];
    var val19 = data2_4096[(alu18+129)];
    var val20 = data2_4096[(alu18+130)];
    var val21 = data2_4096[(alu18+131)];
    var val22 = data2_4096[(alu18+2)];
    var val23 = data2_4096[(alu18+256)];
    var val24 = data2_4096[(alu18+257)];
    var val25 = data2_4096[(alu18+258)];
    var val26 = data2_4096[(alu18+259)];
    var val27 = data2_4096[(alu18+3)];
    var val28 = data2_4096[(alu18+384)];
    var val29 = data2_4096[(alu18+385)];
    var val30 = data2_4096[(alu18+386)];
    var val31 = data2_4096[(alu18+387)];
    buf0[0] = (buf0[0]+(val0*val16)+(val12*val17)+(val2*val22)+(val6*val27));
    buf0[1] = (buf0[1]+(val0*val18)+(val12*val19)+(val2*val20)+(val6*val21));
    buf0[10] = (buf0[10]+(val10*val23)+(val14*val24)+(val4*val25)+(val8*val26));
    buf0[11] = (buf0[11]+(val10*val28)+(val14*val29)+(val4*val30)+(val8*val31));
    buf0[12] = (buf0[12]+(val11*val16)+(val15*val17)+(val5*val22)+(val9*val27));
    buf0[13] = (buf0[13]+(val11*val18)+(val15*val19)+(val5*val20)+(val9*val21));
    buf0[14] = (buf0[14]+(val11*val23)+(val15*val24)+(val5*val25)+(val9*val26));
    buf0[15] = (buf0[15]+(val11*val28)+(val15*val29)+(val5*val30)+(val9*val31));
    buf0[2] = (buf0[2]+(val0*val23)+(val12*val24)+(val2*val25)+(val6*val26));
    buf0[3] = (buf0[3]+(val0*val28)+(val12*val29)+(val2*val30)+(val6*val31));
    buf0[4] = (buf0[4]+(val1*val16)+(val13*val17)+(val3*val22)+(val7*val27));
    buf0[5] = (buf0[5]+(val1*val18)+(val13*val19)+(val3*val20)+(val7*val21));
    buf0[6] = (buf0[6]+(val1*val23)+(val13*val24)+(val3*val25)+(val7*val26));
    buf0[7] = (buf0[7]+(val1*val28)+(val13*val29)+(val3*val30)+(val7*val31));
    buf0[8] = (buf0[8]+(val10*val16)+(val14*val17)+(val4*val22)+(val8*val27));
    buf0[9] = (buf0[9]+(val10*val18)+(val14*val19)+(val4*val20)+(val8*val21));
  }
  var alu36 = (alu0+bitcast<i32>((cast0<<11u)));
  data0_16384[alu36] = buf0[0];
  data0_16384[(alu36+1)] = buf0[4];
  data0_16384[(alu36+1024)] = buf0[2];
  data0_16384[(alu36+1025)] = buf0[6];
  data0_16384[(alu36+1026)] = buf0[10];
  data0_16384[(alu36+1027)] = buf0[14];
  data0_16384[(alu36+1536)] = buf0[3];
  data0_16384[(alu36+1537)] = buf0[7];
  data0_16384[(alu36+1538)] = buf0[11];
  data0_16384[(alu36+1539)] = buf0[15];
  data0_16384[(alu36+2)] = buf0[8];
  data0_16384[(alu36+3)] = buf0[12];
  data0_16384[(alu36+512)] = buf0[1];
  data0_16384[(alu36+513)] = buf0[5];
  data0_16384[(alu36+514)] = buf0[9];
  data0_16384[(alu36+515)] = buf0[13];
}`;

const r_32_16_32 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16384:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val0 = data1_16384[(bitcast<i32>((bitcast<u32>(lidx0)<<5u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<9u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val1 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = (buf1[0]*0.001953125f);
  }
}`;

const r_32_16_32_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16384:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var val0 = data2_32[gidx0];
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val1 = data1_16384[(bitcast<i32>((bitcast<u32>(lidx0)<<5u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<9u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = sqrt(((buf1[0]*0.001953125f)+9.999999747378752e-06f));
  }
}`;

const r_8_8_2_16_4_4_4_32_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_131072:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16384:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_27648:array<f32>;
@compute @workgroup_size(2,16,4) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 8 */
  var lidx0 = i32(lindex.x); /* 2 */
  var lidx1 = i32(lindex.y); /* 16 */
  var lidx2 = i32(lindex.z); /* 4 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(lidx2);
  var cast2 = bitcast<i32>((cast1<<1u));
  var alu0 = (lidx1+1);
  var alu1 = (lidx1<14);
  var alu2 = (lidx1<15);
  var alu3 = (lidx2<3);
  var alu4 = (0<lidx1);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 32; Lidx0++) {
    var val0 = data2_32[Lidx0];
    var val1 = data3_32[Lidx0];
    var cast3 = bitcast<i32>((bitcast<u32>(Lidx0)<<9u));
    var alu21 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (lidx0+Lidx1+1);
      var alu23 = (bitcast<i32>((bitcast<u32>((alu22>>1u))<<6u))+bitcast<i32>((cast0<<6u)));
      var alu24 = (alu23+(bitcast<i32>((bitcast<u32>((lidx1>>1u))<<3u))+cast2)+cast3);
      var alu25 = ((0<(gidx0+lidx0+Lidx1))&((bitcast<i32>((cast0<<1u))+lidx0+Lidx1)<16));
      var val2 = select(0.0f, data1_16384[(alu24+i32(-62))], (alu3&alu2&alu25));
      var alu26 = (alu2&alu25);
      var val3 = select(0.0f, data1_16384[(alu24+i32(-63))], alu26);
      var val4 = select(0.0f, data1_16384[(alu24+i32(-64))], alu26);
      var alu27 = (alu23+(bitcast<i32>((bitcast<u32>((alu0>>1u))<<3u))+cast2)+cast3);
      var val5 = select(0.0f, data1_16384[(alu27+i32(-62))], (alu3&alu1&alu25));
      var alu28 = (alu1&alu25);
      var val6 = select(0.0f, data1_16384[(alu27+i32(-63))], alu28);
      var val7 = select(0.0f, data1_16384[(alu27+i32(-64))], alu28);
      var val8 = select(0.0f, data1_16384[(alu27+i32(-70))], (alu3&alu4&alu25));
      var alu29 = (alu4&alu25);
      var val9 = select(0.0f, data1_16384[(alu27+i32(-71))], alu29);
      var val10 = select(0.0f, data1_16384[(alu27+i32(-72))], alu29);
      var alu30 = ((gidx1*108)+(Lidx1*i32(-9))+(Lidx0*864));
      var val11 = data4_27648[(alu30+100)];
      var val12 = data4_27648[(alu30+101)];
      var val13 = data4_27648[(alu30+102)];
      var val14 = data4_27648[(alu30+103)];
      var val15 = data4_27648[(alu30+104)];
      var val16 = data4_27648[(alu30+105)];
      var val17 = data4_27648[(alu30+106)];
      var val18 = data4_27648[(alu30+107)];
      var val19 = data4_27648[(alu30+18)];
      var val20 = data4_27648[(alu30+19)];
      var val21 = data4_27648[(alu30+20)];
      var val22 = data4_27648[(alu30+21)];
      var val23 = data4_27648[(alu30+22)];
      var val24 = data4_27648[(alu30+23)];
      var val25 = data4_27648[(alu30+24)];
      var val26 = data4_27648[(alu30+25)];
      var val27 = data4_27648[(alu30+26)];
      var val28 = data4_27648[(alu30+45)];
      var val29 = data4_27648[(alu30+46)];
      var val30 = data4_27648[(alu30+47)];
      var val31 = data4_27648[(alu30+48)];
      var val32 = data4_27648[(alu30+49)];
      var val33 = data4_27648[(alu30+50)];
      var val34 = data4_27648[(alu30+51)];
      var val35 = data4_27648[(alu30+52)];
      var val36 = data4_27648[(alu30+53)];
      var val37 = data4_27648[(alu30+72)];
      var val38 = data4_27648[(alu30+73)];
      var val39 = data4_27648[(alu30+74)];
      var val40 = data4_27648[(alu30+75)];
      var val41 = data4_27648[(alu30+76)];
      var val42 = data4_27648[(alu30+77)];
      var val43 = data4_27648[(alu30+78)];
      var val44 = data4_27648[(alu30+79)];
      var val45 = data4_27648[(alu30+80)];
      var val46 = data4_27648[(alu30+99)];
      var alu31 = ((val4-val0)*alu21);
      var alu32 = ((val10-val0)*alu21);
      var alu33 = ((alu22&1)<1);
      var alu34 = (alu33&((lidx1&1)<1));
      var alu35 = (alu25&alu2);
      var alu36 = (alu35&alu34);
      var alu37 = select(0.0f,alu31,(0.0f<alu31));
      var alu38 = select(0.0f,alu37,alu36);
      var alu39 = (alu33&((alu0&1)<1));
      var alu40 = (alu25&alu4);
      var alu41 = (alu40&alu39);
      var alu42 = select(0.0f,alu32,(0.0f<alu32));
      var alu43 = select(0.0f,alu42,alu41);
      var alu44 = ((val7-val0)*alu21);
      var alu45 = (alu25&alu1);
      var alu46 = (alu45&alu39);
      var alu47 = select(0.0f,alu44,(0.0f<alu44));
      var alu48 = select(0.0f,alu47,alu46);
      var alu49 = ((val3-val0)*alu21);
      var alu50 = ((val9-val0)*alu21);
      var alu51 = select(0.0f,alu49,(0.0f<alu49));
      var alu52 = select(0.0f,alu51,alu36);
      var alu53 = select(0.0f,alu50,(0.0f<alu50));
      var alu54 = select(0.0f,alu53,alu41);
      var alu55 = ((val6-val0)*alu21);
      var alu56 = select(0.0f,alu55,(0.0f<alu55));
      var alu57 = select(0.0f,alu56,alu46);
      var alu58 = ((val8-val0)*alu21);
      var alu59 = select(0.0f,alu58,(0.0f<alu58));
      var alu60 = select(0.0f,alu59,(alu40&alu3&alu39));
      var alu61 = ((val2-val0)*alu21);
      var alu62 = select(0.0f,alu61,(0.0f<alu61));
      var alu63 = select(0.0f,alu62,(alu35&alu3&alu34));
      var alu64 = ((val5-val0)*alu21);
      var alu65 = select(0.0f,alu64,(0.0f<alu64));
      var alu66 = select(0.0f,alu65,(alu45&alu3&alu39));
      buf0[0] = (buf0[0]+(alu43*val26)+(alu38*val23)+(alu48*val20));
      buf0[1] = (buf0[1]+(alu43*val35)+(alu38*val32)+(alu48*val29));
      buf0[10] = (buf0[10]+(alu54*val44)+(alu52*val41)+(alu57*val38));
      buf0[11] = (buf0[11]+(alu54*val17)+(alu52*val14)+(alu57*val11));
      buf0[12] = (buf0[12]+(alu54*val27)+(alu60*val25)+(alu52*val24)+(alu63*val22)+(alu57*val21)+(alu66*val19));
      buf0[13] = (buf0[13]+(alu54*val36)+(alu60*val34)+(alu52*val33)+(alu63*val31)+(alu57*val30)+(alu66*val28));
      buf0[14] = (buf0[14]+(alu54*val45)+(alu60*val43)+(alu52*val42)+(alu63*val40)+(alu57*val39)+(alu66*val37));
      buf0[15] = (buf0[15]+(alu54*val18)+(alu60*val16)+(alu52*val15)+(alu63*val13)+(alu57*val12)+(alu66*val46));
      buf0[2] = (buf0[2]+(alu43*val44)+(alu38*val41)+(alu48*val38));
      buf0[3] = (buf0[3]+(alu43*val17)+(alu38*val14)+(alu48*val11));
      buf0[4] = (buf0[4]+(alu43*val27)+(alu54*val25)+(alu38*val24)+(alu52*val22)+(alu48*val21)+(alu57*val19));
      buf0[5] = (buf0[5]+(alu43*val36)+(alu54*val34)+(alu38*val33)+(alu52*val31)+(alu48*val30)+(alu57*val28));
      buf0[6] = (buf0[6]+(alu43*val45)+(alu54*val43)+(alu38*val42)+(alu52*val40)+(alu48*val39)+(alu57*val37));
      buf0[7] = (buf0[7]+(alu43*val18)+(alu54*val16)+(alu38*val15)+(alu52*val13)+(alu48*val12)+(alu57*val46));
      buf0[8] = (buf0[8]+(alu54*val26)+(alu52*val23)+(alu57*val20));
      buf0[9] = (buf0[9]+(alu54*val35)+(alu52*val32)+(alu57*val29));
    }
  }
  var alu85 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<8u))+(bitcast<i32>((bitcast<u32>(lidx1)<<4u))+bitcast<i32>((cast1<<2u)))+bitcast<i32>((bitcast<u32>(gidx1)<<14u)));
  data0_131072[alu85] = buf0[0];
  data0_131072[(alu85+1)] = buf0[4];
  data0_131072[(alu85+12288)] = buf0[3];
  data0_131072[(alu85+12289)] = buf0[7];
  data0_131072[(alu85+12290)] = buf0[11];
  data0_131072[(alu85+12291)] = buf0[15];
  data0_131072[(alu85+2)] = buf0[8];
  data0_131072[(alu85+3)] = buf0[12];
  data0_131072[(alu85+4096)] = buf0[1];
  data0_131072[(alu85+4097)] = buf0[5];
  data0_131072[(alu85+4098)] = buf0[9];
  data0_131072[(alu85+4099)] = buf0[13];
  data0_131072[(alu85+8192)] = buf0[2];
  data0_131072[(alu85+8193)] = buf0[6];
  data0_131072[(alu85+8194)] = buf0[10];
  data0_131072[(alu85+8195)] = buf0[14];
}`;

const r_32_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_131072:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_131072[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val1 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = (buf1[0]*0.000244140625f);
  }
}`;

const r_32_16_256_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_32:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_131072:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 32 */
  var val0 = data2_32[gidx0];
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_131072[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_32[gidx0] = sqrt(((buf1[0]*0.000244140625f)+9.999999747378752e-06f));
  }
}`;

const r_2_64_8_16_4_4_32 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_131072:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_2048:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var val0 = data1_131072[alu0];
  var val1 = data1_131072[(alu0+1)];
  var val2 = data1_131072[(alu0+102400)];
  var val3 = data1_131072[(alu0+102401)];
  var val4 = data1_131072[(alu0+102402)];
  var val5 = data1_131072[(alu0+102403)];
  var val6 = data1_131072[(alu0+106496)];
  var val7 = data1_131072[(alu0+106497)];
  var val8 = data1_131072[(alu0+106498)];
  var val9 = data1_131072[(alu0+106499)];
  var val10 = data1_131072[(alu0+110592)];
  var val11 = data1_131072[(alu0+110593)];
  var val12 = data1_131072[(alu0+110594)];
  var val13 = data1_131072[(alu0+110595)];
  var val14 = data1_131072[(alu0+114688)];
  var val15 = data1_131072[(alu0+114689)];
  var val16 = data1_131072[(alu0+114690)];
  var val17 = data1_131072[(alu0+114691)];
  var val18 = data1_131072[(alu0+118784)];
  var val19 = data1_131072[(alu0+118785)];
  var val20 = data1_131072[(alu0+118786)];
  var val21 = data1_131072[(alu0+118787)];
  var val22 = data1_131072[(alu0+12288)];
  var val23 = data1_131072[(alu0+122880)];
  var val24 = data1_131072[(alu0+122881)];
  var val25 = data1_131072[(alu0+122882)];
  var val26 = data1_131072[(alu0+122883)];
  var val27 = data1_131072[(alu0+12289)];
  var val28 = data1_131072[(alu0+12290)];
  var val29 = data1_131072[(alu0+12291)];
  var val30 = data1_131072[(alu0+126976)];
  var val31 = data1_131072[(alu0+126977)];
  var val32 = data1_131072[(alu0+126978)];
  var val33 = data1_131072[(alu0+126979)];
  var val34 = data1_131072[(alu0+16384)];
  var val35 = data1_131072[(alu0+16385)];
  var val36 = data1_131072[(alu0+16386)];
  var val37 = data1_131072[(alu0+16387)];
  var val38 = data1_131072[(alu0+2)];
  var val39 = data1_131072[(alu0+20480)];
  var val40 = data1_131072[(alu0+20481)];
  var val41 = data1_131072[(alu0+20482)];
  var val42 = data1_131072[(alu0+20483)];
  var val43 = data1_131072[(alu0+24576)];
  var val44 = data1_131072[(alu0+24577)];
  var val45 = data1_131072[(alu0+24578)];
  var val46 = data1_131072[(alu0+24579)];
  var val47 = data1_131072[(alu0+28672)];
  var val48 = data1_131072[(alu0+28673)];
  var val49 = data1_131072[(alu0+28674)];
  var val50 = data1_131072[(alu0+28675)];
  var val51 = data1_131072[(alu0+3)];
  var val52 = data1_131072[(alu0+32768)];
  var val53 = data1_131072[(alu0+32769)];
  var val54 = data1_131072[(alu0+32770)];
  var val55 = data1_131072[(alu0+32771)];
  var val56 = data1_131072[(alu0+36864)];
  var val57 = data1_131072[(alu0+36865)];
  var val58 = data1_131072[(alu0+36866)];
  var val59 = data1_131072[(alu0+36867)];
  var val60 = data1_131072[(alu0+4096)];
  var val61 = data1_131072[(alu0+40960)];
  var val62 = data1_131072[(alu0+40961)];
  var val63 = data1_131072[(alu0+40962)];
  var val64 = data1_131072[(alu0+40963)];
  var val65 = data1_131072[(alu0+4097)];
  var val66 = data1_131072[(alu0+4098)];
  var val67 = data1_131072[(alu0+4099)];
  var val68 = data1_131072[(alu0+45056)];
  var val69 = data1_131072[(alu0+45057)];
  var val70 = data1_131072[(alu0+45058)];
  var val71 = data1_131072[(alu0+45059)];
  var val72 = data1_131072[(alu0+49152)];
  var val73 = data1_131072[(alu0+49153)];
  var val74 = data1_131072[(alu0+49154)];
  var val75 = data1_131072[(alu0+49155)];
  var val76 = data1_131072[(alu0+53248)];
  var val77 = data1_131072[(alu0+53249)];
  var val78 = data1_131072[(alu0+53250)];
  var val79 = data1_131072[(alu0+53251)];
  var val80 = data1_131072[(alu0+57344)];
  var val81 = data1_131072[(alu0+57345)];
  var val82 = data1_131072[(alu0+57346)];
  var val83 = data1_131072[(alu0+57347)];
  var val84 = data1_131072[(alu0+61440)];
  var val85 = data1_131072[(alu0+61441)];
  var val86 = data1_131072[(alu0+61442)];
  var val87 = data1_131072[(alu0+61443)];
  var val88 = data1_131072[(alu0+65536)];
  var val89 = data1_131072[(alu0+65537)];
  var val90 = data1_131072[(alu0+65538)];
  var val91 = data1_131072[(alu0+65539)];
  var val92 = data1_131072[(alu0+69632)];
  var val93 = data1_131072[(alu0+69633)];
  var val94 = data1_131072[(alu0+69634)];
  var val95 = data1_131072[(alu0+69635)];
  var val96 = data1_131072[(alu0+73728)];
  var val97 = data1_131072[(alu0+73729)];
  var val98 = data1_131072[(alu0+73730)];
  var val99 = data1_131072[(alu0+73731)];
  var val100 = data1_131072[(alu0+77824)];
  var val101 = data1_131072[(alu0+77825)];
  var val102 = data1_131072[(alu0+77826)];
  var val103 = data1_131072[(alu0+77827)];
  var val104 = data1_131072[(alu0+8192)];
  var val105 = data1_131072[(alu0+81920)];
  var val106 = data1_131072[(alu0+81921)];
  var val107 = data1_131072[(alu0+81922)];
  var val108 = data1_131072[(alu0+81923)];
  var val109 = data1_131072[(alu0+8193)];
  var val110 = data1_131072[(alu0+8194)];
  var val111 = data1_131072[(alu0+8195)];
  var val112 = data1_131072[(alu0+86016)];
  var val113 = data1_131072[(alu0+86017)];
  var val114 = data1_131072[(alu0+86018)];
  var val115 = data1_131072[(alu0+86019)];
  var val116 = data1_131072[(alu0+90112)];
  var val117 = data1_131072[(alu0+90113)];
  var val118 = data1_131072[(alu0+90114)];
  var val119 = data1_131072[(alu0+90115)];
  var val120 = data1_131072[(alu0+94208)];
  var val121 = data1_131072[(alu0+94209)];
  var val122 = data1_131072[(alu0+94210)];
  var val123 = data1_131072[(alu0+94211)];
  var val124 = data1_131072[(alu0+98304)];
  var val125 = data1_131072[(alu0+98305)];
  var val126 = data1_131072[(alu0+98306)];
  var val127 = data1_131072[(alu0+98307)];
  var val128 = data2_32[0];
  var val129 = data2_32[1];
  var val130 = data2_32[10];
  var val131 = data2_32[11];
  var val132 = data2_32[12];
  var val133 = data2_32[13];
  var val134 = data2_32[14];
  var val135 = data2_32[15];
  var val136 = data2_32[16];
  var val137 = data2_32[17];
  var val138 = data2_32[18];
  var val139 = data2_32[19];
  var val140 = data2_32[2];
  var val141 = data2_32[20];
  var val142 = data2_32[21];
  var val143 = data2_32[22];
  var val144 = data2_32[23];
  var val145 = data2_32[24];
  var val146 = data2_32[25];
  var val147 = data2_32[26];
  var val148 = data2_32[27];
  var val149 = data2_32[28];
  var val150 = data2_32[29];
  var val151 = data2_32[3];
  var val152 = data2_32[30];
  var val153 = data2_32[31];
  var val154 = data2_32[4];
  var val155 = data2_32[5];
  var val156 = data2_32[6];
  var val157 = data2_32[7];
  var val158 = data2_32[8];
  var val159 = data2_32[9];
  var val160 = data3_32[0];
  var val161 = data3_32[1];
  var val162 = data3_32[10];
  var val163 = data3_32[11];
  var val164 = data3_32[12];
  var val165 = data3_32[13];
  var val166 = data3_32[14];
  var val167 = data3_32[15];
  var val168 = data3_32[16];
  var val169 = data3_32[17];
  var val170 = data3_32[18];
  var val171 = data3_32[19];
  var val172 = data3_32[2];
  var val173 = data3_32[20];
  var val174 = data3_32[21];
  var val175 = data3_32[22];
  var val176 = data3_32[23];
  var val177 = data3_32[24];
  var val178 = data3_32[25];
  var val179 = data3_32[26];
  var val180 = data3_32[27];
  var val181 = data3_32[28];
  var val182 = data3_32[29];
  var val183 = data3_32[3];
  var val184 = data3_32[30];
  var val185 = data3_32[31];
  var val186 = data3_32[4];
  var val187 = data3_32[5];
  var val188 = data3_32[6];
  var val189 = data3_32[7];
  var val190 = data3_32[8];
  var val191 = data3_32[9];
  var gidx1 = i32(gindex.y); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var cast0 = bitcast<u32>(gidx1);
  var cast1 = bitcast<u32>(lidx0);
  var alu1 = (bitcast<i32>((cast0<<10u))+bitcast<i32>((cast1<<7u)));
  var val192 = data4_2048[alu1];
  var val193 = data4_2048[(alu1+1)];
  var val194 = data4_2048[(alu1+10)];
  var val195 = data4_2048[(alu1+100)];
  var val196 = data4_2048[(alu1+101)];
  var val197 = data4_2048[(alu1+102)];
  var val198 = data4_2048[(alu1+103)];
  var val199 = data4_2048[(alu1+104)];
  var val200 = data4_2048[(alu1+105)];
  var val201 = data4_2048[(alu1+106)];
  var val202 = data4_2048[(alu1+107)];
  var val203 = data4_2048[(alu1+108)];
  var val204 = data4_2048[(alu1+109)];
  var val205 = data4_2048[(alu1+11)];
  var val206 = data4_2048[(alu1+110)];
  var val207 = data4_2048[(alu1+111)];
  var val208 = data4_2048[(alu1+112)];
  var val209 = data4_2048[(alu1+113)];
  var val210 = data4_2048[(alu1+114)];
  var val211 = data4_2048[(alu1+115)];
  var val212 = data4_2048[(alu1+116)];
  var val213 = data4_2048[(alu1+117)];
  var val214 = data4_2048[(alu1+118)];
  var val215 = data4_2048[(alu1+119)];
  var val216 = data4_2048[(alu1+12)];
  var val217 = data4_2048[(alu1+120)];
  var val218 = data4_2048[(alu1+121)];
  var val219 = data4_2048[(alu1+122)];
  var val220 = data4_2048[(alu1+123)];
  var val221 = data4_2048[(alu1+124)];
  var val222 = data4_2048[(alu1+125)];
  var val223 = data4_2048[(alu1+126)];
  var val224 = data4_2048[(alu1+127)];
  var val225 = data4_2048[(alu1+13)];
  var val226 = data4_2048[(alu1+14)];
  var val227 = data4_2048[(alu1+15)];
  var val228 = data4_2048[(alu1+16)];
  var val229 = data4_2048[(alu1+17)];
  var val230 = data4_2048[(alu1+18)];
  var val231 = data4_2048[(alu1+19)];
  var val232 = data4_2048[(alu1+2)];
  var val233 = data4_2048[(alu1+20)];
  var val234 = data4_2048[(alu1+21)];
  var val235 = data4_2048[(alu1+22)];
  var val236 = data4_2048[(alu1+23)];
  var val237 = data4_2048[(alu1+24)];
  var val238 = data4_2048[(alu1+25)];
  var val239 = data4_2048[(alu1+26)];
  var val240 = data4_2048[(alu1+27)];
  var val241 = data4_2048[(alu1+28)];
  var val242 = data4_2048[(alu1+29)];
  var val243 = data4_2048[(alu1+3)];
  var val244 = data4_2048[(alu1+30)];
  var val245 = data4_2048[(alu1+31)];
  var val246 = data4_2048[(alu1+32)];
  var val247 = data4_2048[(alu1+33)];
  var val248 = data4_2048[(alu1+34)];
  var val249 = data4_2048[(alu1+35)];
  var val250 = data4_2048[(alu1+36)];
  var val251 = data4_2048[(alu1+37)];
  var val252 = data4_2048[(alu1+38)];
  var val253 = data4_2048[(alu1+39)];
  var val254 = data4_2048[(alu1+4)];
  var val255 = data4_2048[(alu1+40)];
  var val256 = data4_2048[(alu1+41)];
  var val257 = data4_2048[(alu1+42)];
  var val258 = data4_2048[(alu1+43)];
  var val259 = data4_2048[(alu1+44)];
  var val260 = data4_2048[(alu1+45)];
  var val261 = data4_2048[(alu1+46)];
  var val262 = data4_2048[(alu1+47)];
  var val263 = data4_2048[(alu1+48)];
  var val264 = data4_2048[(alu1+49)];
  var val265 = data4_2048[(alu1+5)];
  var val266 = data4_2048[(alu1+50)];
  var val267 = data4_2048[(alu1+51)];
  var val268 = data4_2048[(alu1+52)];
  var val269 = data4_2048[(alu1+53)];
  var val270 = data4_2048[(alu1+54)];
  var val271 = data4_2048[(alu1+55)];
  var val272 = data4_2048[(alu1+56)];
  var val273 = data4_2048[(alu1+57)];
  var val274 = data4_2048[(alu1+58)];
  var val275 = data4_2048[(alu1+59)];
  var val276 = data4_2048[(alu1+6)];
  var val277 = data4_2048[(alu1+60)];
  var val278 = data4_2048[(alu1+61)];
  var val279 = data4_2048[(alu1+62)];
  var val280 = data4_2048[(alu1+63)];
  var val281 = data4_2048[(alu1+64)];
  var val282 = data4_2048[(alu1+65)];
  var val283 = data4_2048[(alu1+66)];
  var val284 = data4_2048[(alu1+67)];
  var val285 = data4_2048[(alu1+68)];
  var val286 = data4_2048[(alu1+69)];
  var val287 = data4_2048[(alu1+7)];
  var val288 = data4_2048[(alu1+70)];
  var val289 = data4_2048[(alu1+71)];
  var val290 = data4_2048[(alu1+72)];
  var val291 = data4_2048[(alu1+73)];
  var val292 = data4_2048[(alu1+74)];
  var val293 = data4_2048[(alu1+75)];
  var val294 = data4_2048[(alu1+76)];
  var val295 = data4_2048[(alu1+77)];
  var val296 = data4_2048[(alu1+78)];
  var val297 = data4_2048[(alu1+79)];
  var val298 = data4_2048[(alu1+8)];
  var val299 = data4_2048[(alu1+80)];
  var val300 = data4_2048[(alu1+81)];
  var val301 = data4_2048[(alu1+82)];
  var val302 = data4_2048[(alu1+83)];
  var val303 = data4_2048[(alu1+84)];
  var val304 = data4_2048[(alu1+85)];
  var val305 = data4_2048[(alu1+86)];
  var val306 = data4_2048[(alu1+87)];
  var val307 = data4_2048[(alu1+88)];
  var val308 = data4_2048[(alu1+89)];
  var val309 = data4_2048[(alu1+9)];
  var val310 = data4_2048[(alu1+90)];
  var val311 = data4_2048[(alu1+91)];
  var val312 = data4_2048[(alu1+92)];
  var val313 = data4_2048[(alu1+93)];
  var val314 = data4_2048[(alu1+94)];
  var val315 = data4_2048[(alu1+95)];
  var val316 = data4_2048[(alu1+96)];
  var val317 = data4_2048[(alu1+97)];
  var val318 = data4_2048[(alu1+98)];
  var val319 = data4_2048[(alu1+99)];
  var alu2 = (alu0+(bitcast<i32>((cast0<<17u))+bitcast<i32>((cast1<<14u))));
  var alu3 = (1/val160);
  var alu4 = (1/val161);
  var alu5 = (1/val162);
  var alu6 = (1/val163);
  var alu7 = (1/val164);
  var alu8 = (1/val165);
  var alu9 = (1/val166);
  var alu10 = (1/val167);
  var alu11 = (1/val168);
  var alu12 = (1/val169);
  var alu13 = (1/val170);
  var alu14 = (1/val171);
  var alu15 = (1/val172);
  var alu16 = (1/val173);
  var alu17 = (1/val174);
  var alu18 = (1/val175);
  var alu19 = (1/val176);
  var alu20 = (1/val177);
  var alu21 = (1/val178);
  var alu22 = (1/val179);
  var alu23 = (1/val180);
  var alu24 = (1/val181);
  var alu25 = (1/val182);
  var alu26 = (1/val183);
  var alu27 = (1/val184);
  var alu28 = (1/val185);
  var alu29 = (1/val186);
  var alu30 = (1/val187);
  var alu31 = (1/val188);
  var alu32 = (1/val189);
  var alu33 = (1/val190);
  var alu34 = (1/val191);
  var alu35 = ((val0-val128)*alu3);
  var alu36 = ((val60-val129)*alu4);
  var alu37 = select(0.0f,alu35,(0.0f<alu35));
  var alu38 = select(0.0f,alu36,(0.0f<alu36));
  var alu39 = ((val104-val140)*alu15);
  var alu40 = select(0.0f,alu39,(0.0f<alu39));
  var alu41 = ((val22-val151)*alu26);
  var alu42 = select(0.0f,alu41,(0.0f<alu41));
  var alu43 = ((val34-val154)*alu29);
  var alu44 = select(0.0f,alu43,(0.0f<alu43));
  var alu45 = ((val39-val155)*alu30);
  var alu46 = select(0.0f,alu45,(0.0f<alu45));
  var alu47 = ((val43-val156)*alu31);
  var alu48 = select(0.0f,alu47,(0.0f<alu47));
  var alu49 = ((val47-val157)*alu32);
  var alu50 = select(0.0f,alu49,(0.0f<alu49));
  var alu51 = ((val52-val158)*alu33);
  var alu52 = select(0.0f,alu51,(0.0f<alu51));
  var alu53 = ((val56-val159)*alu34);
  var alu54 = select(0.0f,alu53,(0.0f<alu53));
  var alu55 = ((val61-val130)*alu5);
  var alu56 = select(0.0f,alu55,(0.0f<alu55));
  var alu57 = ((val68-val131)*alu6);
  var alu58 = select(0.0f,alu57,(0.0f<alu57));
  var alu59 = ((val72-val132)*alu7);
  var alu60 = select(0.0f,alu59,(0.0f<alu59));
  var alu61 = ((val76-val133)*alu8);
  var alu62 = select(0.0f,alu61,(0.0f<alu61));
  var alu63 = ((val80-val134)*alu9);
  var alu64 = select(0.0f,alu63,(0.0f<alu63));
  var alu65 = ((val84-val135)*alu10);
  var alu66 = select(0.0f,alu65,(0.0f<alu65));
  var alu67 = ((val88-val136)*alu11);
  var alu68 = select(0.0f,alu67,(0.0f<alu67));
  var alu69 = ((val92-val137)*alu12);
  var alu70 = select(0.0f,alu69,(0.0f<alu69));
  var alu71 = ((val96-val138)*alu13);
  var alu72 = select(0.0f,alu71,(0.0f<alu71));
  var alu73 = ((val100-val139)*alu14);
  var alu74 = select(0.0f,alu73,(0.0f<alu73));
  var alu75 = ((val105-val141)*alu16);
  var alu76 = select(0.0f,alu75,(0.0f<alu75));
  var alu77 = ((val112-val142)*alu17);
  var alu78 = select(0.0f,alu77,(0.0f<alu77));
  var alu79 = ((val116-val143)*alu18);
  var alu80 = select(0.0f,alu79,(0.0f<alu79));
  var alu81 = ((val120-val144)*alu19);
  var alu82 = select(0.0f,alu81,(0.0f<alu81));
  var alu83 = ((val124-val145)*alu20);
  var alu84 = select(0.0f,alu83,(0.0f<alu83));
  var alu85 = ((val2-val146)*alu21);
  var alu86 = select(0.0f,alu85,(0.0f<alu85));
  var alu87 = ((val6-val147)*alu22);
  var alu88 = select(0.0f,alu87,(0.0f<alu87));
  var alu89 = ((val10-val148)*alu23);
  var alu90 = select(0.0f,alu89,(0.0f<alu89));
  var alu91 = ((val14-val149)*alu24);
  var alu92 = select(0.0f,alu91,(0.0f<alu91));
  var alu93 = ((val18-val150)*alu25);
  var alu94 = select(0.0f,alu93,(0.0f<alu93));
  var alu95 = ((val23-val152)*alu27);
  var alu96 = select(0.0f,alu95,(0.0f<alu95));
  var alu97 = ((val30-val153)*alu28);
  var alu98 = select(0.0f,alu97,(0.0f<alu97));
  var alu99 = ((val1-val128)*alu3);
  var alu100 = ((val65-val129)*alu4);
  var alu101 = select(0.0f,alu99,(0.0f<alu99));
  var alu102 = select(0.0f,alu100,(0.0f<alu100));
  var alu103 = ((val109-val140)*alu15);
  var alu104 = select(0.0f,alu103,(0.0f<alu103));
  var alu105 = ((val27-val151)*alu26);
  var alu106 = select(0.0f,alu105,(0.0f<alu105));
  var alu107 = ((val35-val154)*alu29);
  var alu108 = select(0.0f,alu107,(0.0f<alu107));
  var alu109 = ((val40-val155)*alu30);
  var alu110 = select(0.0f,alu109,(0.0f<alu109));
  var alu111 = ((val44-val156)*alu31);
  var alu112 = select(0.0f,alu111,(0.0f<alu111));
  var alu113 = ((val48-val157)*alu32);
  var alu114 = select(0.0f,alu113,(0.0f<alu113));
  var alu115 = ((val53-val158)*alu33);
  var alu116 = select(0.0f,alu115,(0.0f<alu115));
  var alu117 = ((val57-val159)*alu34);
  var alu118 = select(0.0f,alu117,(0.0f<alu117));
  var alu119 = ((val62-val130)*alu5);
  var alu120 = select(0.0f,alu119,(0.0f<alu119));
  var alu121 = ((val69-val131)*alu6);
  var alu122 = select(0.0f,alu121,(0.0f<alu121));
  var alu123 = ((val73-val132)*alu7);
  var alu124 = select(0.0f,alu123,(0.0f<alu123));
  var alu125 = ((val77-val133)*alu8);
  var alu126 = select(0.0f,alu125,(0.0f<alu125));
  var alu127 = ((val81-val134)*alu9);
  var alu128 = select(0.0f,alu127,(0.0f<alu127));
  var alu129 = ((val85-val135)*alu10);
  var alu130 = select(0.0f,alu129,(0.0f<alu129));
  var alu131 = ((val89-val136)*alu11);
  var alu132 = select(0.0f,alu131,(0.0f<alu131));
  var alu133 = ((val93-val137)*alu12);
  var alu134 = select(0.0f,alu133,(0.0f<alu133));
  var alu135 = ((val97-val138)*alu13);
  var alu136 = select(0.0f,alu135,(0.0f<alu135));
  var alu137 = ((val101-val139)*alu14);
  var alu138 = select(0.0f,alu137,(0.0f<alu137));
  var alu139 = ((val106-val141)*alu16);
  var alu140 = select(0.0f,alu139,(0.0f<alu139));
  var alu141 = ((val113-val142)*alu17);
  var alu142 = select(0.0f,alu141,(0.0f<alu141));
  var alu143 = ((val117-val143)*alu18);
  var alu144 = select(0.0f,alu143,(0.0f<alu143));
  var alu145 = ((val121-val144)*alu19);
  var alu146 = select(0.0f,alu145,(0.0f<alu145));
  var alu147 = ((val125-val145)*alu20);
  var alu148 = select(0.0f,alu147,(0.0f<alu147));
  var alu149 = ((val3-val146)*alu21);
  var alu150 = select(0.0f,alu149,(0.0f<alu149));
  var alu151 = ((val7-val147)*alu22);
  var alu152 = select(0.0f,alu151,(0.0f<alu151));
  var alu153 = ((val11-val148)*alu23);
  var alu154 = select(0.0f,alu153,(0.0f<alu153));
  var alu155 = ((val15-val149)*alu24);
  var alu156 = select(0.0f,alu155,(0.0f<alu155));
  var alu157 = ((val19-val150)*alu25);
  var alu158 = select(0.0f,alu157,(0.0f<alu157));
  var alu159 = ((val24-val152)*alu27);
  var alu160 = select(0.0f,alu159,(0.0f<alu159));
  var alu161 = ((val31-val153)*alu28);
  var alu162 = select(0.0f,alu161,(0.0f<alu161));
  var alu163 = ((val38-val128)*alu3);
  var alu164 = ((val66-val129)*alu4);
  var alu165 = select(0.0f,alu163,(0.0f<alu163));
  var alu166 = select(0.0f,alu164,(0.0f<alu164));
  var alu167 = ((val110-val140)*alu15);
  var alu168 = select(0.0f,alu167,(0.0f<alu167));
  var alu169 = ((val28-val151)*alu26);
  var alu170 = select(0.0f,alu169,(0.0f<alu169));
  var alu171 = ((val36-val154)*alu29);
  var alu172 = select(0.0f,alu171,(0.0f<alu171));
  var alu173 = ((val41-val155)*alu30);
  var alu174 = select(0.0f,alu173,(0.0f<alu173));
  var alu175 = ((val45-val156)*alu31);
  var alu176 = select(0.0f,alu175,(0.0f<alu175));
  var alu177 = ((val49-val157)*alu32);
  var alu178 = select(0.0f,alu177,(0.0f<alu177));
  var alu179 = ((val54-val158)*alu33);
  var alu180 = select(0.0f,alu179,(0.0f<alu179));
  var alu181 = ((val58-val159)*alu34);
  var alu182 = select(0.0f,alu181,(0.0f<alu181));
  var alu183 = ((val63-val130)*alu5);
  var alu184 = select(0.0f,alu183,(0.0f<alu183));
  var alu185 = ((val70-val131)*alu6);
  var alu186 = select(0.0f,alu185,(0.0f<alu185));
  var alu187 = ((val74-val132)*alu7);
  var alu188 = select(0.0f,alu187,(0.0f<alu187));
  var alu189 = ((val78-val133)*alu8);
  var alu190 = select(0.0f,alu189,(0.0f<alu189));
  var alu191 = ((val82-val134)*alu9);
  var alu192 = select(0.0f,alu191,(0.0f<alu191));
  var alu193 = ((val86-val135)*alu10);
  var alu194 = select(0.0f,alu193,(0.0f<alu193));
  var alu195 = ((val90-val136)*alu11);
  var alu196 = select(0.0f,alu195,(0.0f<alu195));
  var alu197 = ((val94-val137)*alu12);
  var alu198 = select(0.0f,alu197,(0.0f<alu197));
  var alu199 = ((val98-val138)*alu13);
  var alu200 = select(0.0f,alu199,(0.0f<alu199));
  var alu201 = ((val102-val139)*alu14);
  var alu202 = select(0.0f,alu201,(0.0f<alu201));
  var alu203 = ((val107-val141)*alu16);
  var alu204 = select(0.0f,alu203,(0.0f<alu203));
  var alu205 = ((val114-val142)*alu17);
  var alu206 = select(0.0f,alu205,(0.0f<alu205));
  var alu207 = ((val118-val143)*alu18);
  var alu208 = select(0.0f,alu207,(0.0f<alu207));
  var alu209 = ((val122-val144)*alu19);
  var alu210 = select(0.0f,alu209,(0.0f<alu209));
  var alu211 = ((val126-val145)*alu20);
  var alu212 = select(0.0f,alu211,(0.0f<alu211));
  var alu213 = ((val4-val146)*alu21);
  var alu214 = select(0.0f,alu213,(0.0f<alu213));
  var alu215 = ((val8-val147)*alu22);
  var alu216 = select(0.0f,alu215,(0.0f<alu215));
  var alu217 = ((val12-val148)*alu23);
  var alu218 = select(0.0f,alu217,(0.0f<alu217));
  var alu219 = ((val16-val149)*alu24);
  var alu220 = select(0.0f,alu219,(0.0f<alu219));
  var alu221 = ((val20-val150)*alu25);
  var alu222 = select(0.0f,alu221,(0.0f<alu221));
  var alu223 = ((val25-val152)*alu27);
  var alu224 = select(0.0f,alu223,(0.0f<alu223));
  var alu225 = ((val32-val153)*alu28);
  var alu226 = select(0.0f,alu225,(0.0f<alu225));
  var alu227 = ((val51-val128)*alu3);
  var alu228 = ((val67-val129)*alu4);
  var alu229 = select(0.0f,alu227,(0.0f<alu227));
  var alu230 = select(0.0f,alu228,(0.0f<alu228));
  var alu231 = ((val111-val140)*alu15);
  var alu232 = select(0.0f,alu231,(0.0f<alu231));
  var alu233 = ((val29-val151)*alu26);
  var alu234 = select(0.0f,alu233,(0.0f<alu233));
  var alu235 = ((val37-val154)*alu29);
  var alu236 = select(0.0f,alu235,(0.0f<alu235));
  var alu237 = ((val42-val155)*alu30);
  var alu238 = select(0.0f,alu237,(0.0f<alu237));
  var alu239 = ((val46-val156)*alu31);
  var alu240 = select(0.0f,alu239,(0.0f<alu239));
  var alu241 = ((val50-val157)*alu32);
  var alu242 = select(0.0f,alu241,(0.0f<alu241));
  var alu243 = ((val55-val158)*alu33);
  var alu244 = select(0.0f,alu243,(0.0f<alu243));
  var alu245 = ((val59-val159)*alu34);
  var alu246 = select(0.0f,alu245,(0.0f<alu245));
  var alu247 = ((val64-val130)*alu5);
  var alu248 = select(0.0f,alu247,(0.0f<alu247));
  var alu249 = ((val71-val131)*alu6);
  var alu250 = select(0.0f,alu249,(0.0f<alu249));
  var alu251 = ((val75-val132)*alu7);
  var alu252 = select(0.0f,alu251,(0.0f<alu251));
  var alu253 = ((val79-val133)*alu8);
  var alu254 = select(0.0f,alu253,(0.0f<alu253));
  var alu255 = ((val83-val134)*alu9);
  var alu256 = select(0.0f,alu255,(0.0f<alu255));
  var alu257 = ((val87-val135)*alu10);
  var alu258 = select(0.0f,alu257,(0.0f<alu257));
  var alu259 = ((val91-val136)*alu11);
  var alu260 = select(0.0f,alu259,(0.0f<alu259));
  var alu261 = ((val95-val137)*alu12);
  var alu262 = select(0.0f,alu261,(0.0f<alu261));
  var alu263 = ((val99-val138)*alu13);
  var alu264 = select(0.0f,alu263,(0.0f<alu263));
  var alu265 = ((val103-val139)*alu14);
  var alu266 = select(0.0f,alu265,(0.0f<alu265));
  var alu267 = ((val108-val141)*alu16);
  var alu268 = select(0.0f,alu267,(0.0f<alu267));
  var alu269 = ((val115-val142)*alu17);
  var alu270 = select(0.0f,alu269,(0.0f<alu269));
  var alu271 = ((val119-val143)*alu18);
  var alu272 = select(0.0f,alu271,(0.0f<alu271));
  var alu273 = ((val123-val144)*alu19);
  var alu274 = select(0.0f,alu273,(0.0f<alu273));
  var alu275 = ((val127-val145)*alu20);
  var alu276 = select(0.0f,alu275,(0.0f<alu275));
  var alu277 = ((val5-val146)*alu21);
  var alu278 = select(0.0f,alu277,(0.0f<alu277));
  var alu279 = ((val9-val147)*alu22);
  var alu280 = select(0.0f,alu279,(0.0f<alu279));
  var alu281 = ((val13-val148)*alu23);
  var alu282 = select(0.0f,alu281,(0.0f<alu281));
  var alu283 = ((val17-val149)*alu24);
  var alu284 = select(0.0f,alu283,(0.0f<alu283));
  var alu285 = ((val21-val150)*alu25);
  var alu286 = select(0.0f,alu285,(0.0f<alu285));
  var alu287 = ((val26-val152)*alu27);
  var alu288 = select(0.0f,alu287,(0.0f<alu287));
  var alu289 = ((val33-val153)*alu28);
  var alu290 = select(0.0f,alu289,(0.0f<alu289));
  data0_262144[alu2] = ((alu37*val192)+(alu38*val193)+(alu40*val232)+(alu42*val243)+(alu44*val254)+(alu46*val265)+(alu48*val276)+(alu50*val287)+(alu52*val298)+(alu54*val309)+(alu56*val194)+(alu58*val205)+(alu60*val216)+(alu62*val225)+(alu64*val226)+(alu66*val227)+(alu68*val228)+(alu70*val229)+(alu72*val230)+(alu74*val231)+(alu76*val233)+(alu78*val234)+(alu80*val235)+(alu82*val236)+(alu84*val237)+(alu86*val238)+(alu88*val239)+(alu90*val240)+(alu92*val241)+(alu94*val242)+(alu96*val244)+(alu98*val245));
  data0_262144[(alu2+1)] = ((alu101*val192)+(alu102*val193)+(alu104*val232)+(alu106*val243)+(alu108*val254)+(alu110*val265)+(alu112*val276)+(alu114*val287)+(alu116*val298)+(alu118*val309)+(alu120*val194)+(alu122*val205)+(alu124*val216)+(alu126*val225)+(alu128*val226)+(alu130*val227)+(alu132*val228)+(alu134*val229)+(alu136*val230)+(alu138*val231)+(alu140*val233)+(alu142*val234)+(alu144*val235)+(alu146*val236)+(alu148*val237)+(alu150*val238)+(alu152*val239)+(alu154*val240)+(alu156*val241)+(alu158*val242)+(alu160*val244)+(alu162*val245));
  data0_262144[(alu2+12288)] = ((alu37*val316)+(alu38*val317)+(alu40*val318)+(alu42*val319)+(alu44*val195)+(alu46*val196)+(alu48*val197)+(alu50*val198)+(alu52*val199)+(alu54*val200)+(alu56*val201)+(alu58*val202)+(alu60*val203)+(alu62*val204)+(alu64*val206)+(alu66*val207)+(alu68*val208)+(alu70*val209)+(alu72*val210)+(alu74*val211)+(alu76*val212)+(alu78*val213)+(alu80*val214)+(alu82*val215)+(alu84*val217)+(alu86*val218)+(alu88*val219)+(alu90*val220)+(alu92*val221)+(alu94*val222)+(alu96*val223)+(alu98*val224));
  data0_262144[(alu2+12289)] = ((alu101*val316)+(alu102*val317)+(alu104*val318)+(alu106*val319)+(alu108*val195)+(alu110*val196)+(alu112*val197)+(alu114*val198)+(alu116*val199)+(alu118*val200)+(alu120*val201)+(alu122*val202)+(alu124*val203)+(alu126*val204)+(alu128*val206)+(alu130*val207)+(alu132*val208)+(alu134*val209)+(alu136*val210)+(alu138*val211)+(alu140*val212)+(alu142*val213)+(alu144*val214)+(alu146*val215)+(alu148*val217)+(alu150*val218)+(alu152*val219)+(alu154*val220)+(alu156*val221)+(alu158*val222)+(alu160*val223)+(alu162*val224));
  data0_262144[(alu2+12290)] = ((alu165*val316)+(alu166*val317)+(alu168*val318)+(alu170*val319)+(alu172*val195)+(alu174*val196)+(alu176*val197)+(alu178*val198)+(alu180*val199)+(alu182*val200)+(alu184*val201)+(alu186*val202)+(alu188*val203)+(alu190*val204)+(alu192*val206)+(alu194*val207)+(alu196*val208)+(alu198*val209)+(alu200*val210)+(alu202*val211)+(alu204*val212)+(alu206*val213)+(alu208*val214)+(alu210*val215)+(alu212*val217)+(alu214*val218)+(alu216*val219)+(alu218*val220)+(alu220*val221)+(alu222*val222)+(alu224*val223)+(alu226*val224));
  data0_262144[(alu2+12291)] = ((alu229*val316)+(alu230*val317)+(alu232*val318)+(alu234*val319)+(alu236*val195)+(alu238*val196)+(alu240*val197)+(alu242*val198)+(alu244*val199)+(alu246*val200)+(alu248*val201)+(alu250*val202)+(alu252*val203)+(alu254*val204)+(alu256*val206)+(alu258*val207)+(alu260*val208)+(alu262*val209)+(alu264*val210)+(alu266*val211)+(alu268*val212)+(alu270*val213)+(alu272*val214)+(alu274*val215)+(alu276*val217)+(alu278*val218)+(alu280*val219)+(alu282*val220)+(alu284*val221)+(alu286*val222)+(alu288*val223)+(alu290*val224));
  data0_262144[(alu2+2)] = ((alu165*val192)+(alu166*val193)+(alu168*val232)+(alu170*val243)+(alu172*val254)+(alu174*val265)+(alu176*val276)+(alu178*val287)+(alu180*val298)+(alu182*val309)+(alu184*val194)+(alu186*val205)+(alu188*val216)+(alu190*val225)+(alu192*val226)+(alu194*val227)+(alu196*val228)+(alu198*val229)+(alu200*val230)+(alu202*val231)+(alu204*val233)+(alu206*val234)+(alu208*val235)+(alu210*val236)+(alu212*val237)+(alu214*val238)+(alu216*val239)+(alu218*val240)+(alu220*val241)+(alu222*val242)+(alu224*val244)+(alu226*val245));
  data0_262144[(alu2+3)] = ((alu229*val192)+(alu230*val193)+(alu232*val232)+(alu234*val243)+(alu236*val254)+(alu238*val265)+(alu240*val276)+(alu242*val287)+(alu244*val298)+(alu246*val309)+(alu248*val194)+(alu250*val205)+(alu252*val216)+(alu254*val225)+(alu256*val226)+(alu258*val227)+(alu260*val228)+(alu262*val229)+(alu264*val230)+(alu266*val231)+(alu268*val233)+(alu270*val234)+(alu272*val235)+(alu274*val236)+(alu276*val237)+(alu278*val238)+(alu280*val239)+(alu282*val240)+(alu284*val241)+(alu286*val242)+(alu288*val244)+(alu290*val245));
  data0_262144[(alu2+4096)] = ((alu37*val246)+(alu38*val247)+(alu40*val248)+(alu42*val249)+(alu44*val250)+(alu46*val251)+(alu48*val252)+(alu50*val253)+(alu52*val255)+(alu54*val256)+(alu56*val257)+(alu58*val258)+(alu60*val259)+(alu62*val260)+(alu64*val261)+(alu66*val262)+(alu68*val263)+(alu70*val264)+(alu72*val266)+(alu74*val267)+(alu76*val268)+(alu78*val269)+(alu80*val270)+(alu82*val271)+(alu84*val272)+(alu86*val273)+(alu88*val274)+(alu90*val275)+(alu92*val277)+(alu94*val278)+(alu96*val279)+(alu98*val280));
  data0_262144[(alu2+4097)] = ((alu101*val246)+(alu102*val247)+(alu104*val248)+(alu106*val249)+(alu108*val250)+(alu110*val251)+(alu112*val252)+(alu114*val253)+(alu116*val255)+(alu118*val256)+(alu120*val257)+(alu122*val258)+(alu124*val259)+(alu126*val260)+(alu128*val261)+(alu130*val262)+(alu132*val263)+(alu134*val264)+(alu136*val266)+(alu138*val267)+(alu140*val268)+(alu142*val269)+(alu144*val270)+(alu146*val271)+(alu148*val272)+(alu150*val273)+(alu152*val274)+(alu154*val275)+(alu156*val277)+(alu158*val278)+(alu160*val279)+(alu162*val280));
  data0_262144[(alu2+4098)] = ((alu165*val246)+(alu166*val247)+(alu168*val248)+(alu170*val249)+(alu172*val250)+(alu174*val251)+(alu176*val252)+(alu178*val253)+(alu180*val255)+(alu182*val256)+(alu184*val257)+(alu186*val258)+(alu188*val259)+(alu190*val260)+(alu192*val261)+(alu194*val262)+(alu196*val263)+(alu198*val264)+(alu200*val266)+(alu202*val267)+(alu204*val268)+(alu206*val269)+(alu208*val270)+(alu210*val271)+(alu212*val272)+(alu214*val273)+(alu216*val274)+(alu218*val275)+(alu220*val277)+(alu222*val278)+(alu224*val279)+(alu226*val280));
  data0_262144[(alu2+4099)] = ((alu229*val246)+(alu230*val247)+(alu232*val248)+(alu234*val249)+(alu236*val250)+(alu238*val251)+(alu240*val252)+(alu242*val253)+(alu244*val255)+(alu246*val256)+(alu248*val257)+(alu250*val258)+(alu252*val259)+(alu254*val260)+(alu256*val261)+(alu258*val262)+(alu260*val263)+(alu262*val264)+(alu264*val266)+(alu266*val267)+(alu268*val268)+(alu270*val269)+(alu272*val270)+(alu274*val271)+(alu276*val272)+(alu278*val273)+(alu280*val274)+(alu282*val275)+(alu284*val277)+(alu286*val278)+(alu288*val279)+(alu290*val280));
  data0_262144[(alu2+8192)] = ((alu37*val281)+(alu38*val282)+(alu40*val283)+(alu42*val284)+(alu44*val285)+(alu46*val286)+(alu48*val288)+(alu50*val289)+(alu52*val290)+(alu54*val291)+(alu56*val292)+(alu58*val293)+(alu60*val294)+(alu62*val295)+(alu64*val296)+(alu66*val297)+(alu68*val299)+(alu70*val300)+(alu72*val301)+(alu74*val302)+(alu76*val303)+(alu78*val304)+(alu80*val305)+(alu82*val306)+(alu84*val307)+(alu86*val308)+(alu88*val310)+(alu90*val311)+(alu92*val312)+(alu94*val313)+(alu96*val314)+(alu98*val315));
  data0_262144[(alu2+8193)] = ((alu101*val281)+(alu102*val282)+(alu104*val283)+(alu106*val284)+(alu108*val285)+(alu110*val286)+(alu112*val288)+(alu114*val289)+(alu116*val290)+(alu118*val291)+(alu120*val292)+(alu122*val293)+(alu124*val294)+(alu126*val295)+(alu128*val296)+(alu130*val297)+(alu132*val299)+(alu134*val300)+(alu136*val301)+(alu138*val302)+(alu140*val303)+(alu142*val304)+(alu144*val305)+(alu146*val306)+(alu148*val307)+(alu150*val308)+(alu152*val310)+(alu154*val311)+(alu156*val312)+(alu158*val313)+(alu160*val314)+(alu162*val315));
  data0_262144[(alu2+8194)] = ((alu165*val281)+(alu166*val282)+(alu168*val283)+(alu170*val284)+(alu172*val285)+(alu174*val286)+(alu176*val288)+(alu178*val289)+(alu180*val290)+(alu182*val291)+(alu184*val292)+(alu186*val293)+(alu188*val294)+(alu190*val295)+(alu192*val296)+(alu194*val297)+(alu196*val299)+(alu198*val300)+(alu200*val301)+(alu202*val302)+(alu204*val303)+(alu206*val304)+(alu208*val305)+(alu210*val306)+(alu212*val307)+(alu214*val308)+(alu216*val310)+(alu218*val311)+(alu220*val312)+(alu222*val313)+(alu224*val314)+(alu226*val315));
  data0_262144[(alu2+8195)] = ((alu229*val281)+(alu230*val282)+(alu232*val283)+(alu234*val284)+(alu236*val285)+(alu238*val286)+(alu240*val288)+(alu242*val289)+(alu244*val290)+(alu246*val291)+(alu248*val292)+(alu250*val293)+(alu252*val294)+(alu254*val295)+(alu256*val296)+(alu258*val297)+(alu260*val299)+(alu262*val300)+(alu264*val301)+(alu266*val302)+(alu268*val303)+(alu270*val304)+(alu272*val305)+(alu274*val306)+(alu276*val307)+(alu278*val308)+(alu280*val310)+(alu282*val311)+(alu284*val312)+(alu286*val313)+(alu288*val314)+(alu290*val315));
}`;

const E_8_64_8_16_4_v2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_64:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_262144:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 64 */
  var gidx1 = i32(gindex.y); /* 8 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<15u))+bitcast<i32>((bitcast<u32>(lidx0)<<12u))));
  var val0 = data1_262144[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_262144[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_262144[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_262144[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_64[alu4];
  var val5 = data3_64[alu4];
  var val6 = data4_262144[alu0];
  var val7 = data4_262144[alu1];
  var val8 = data4_262144[alu2];
  var val9 = data4_262144[alu3];
  var alu5 = (1/val5);
  var alu6 = ((val0-val4)*alu5);
  var alu7 = select(0.0f,alu6,(0.0f<alu6));
  var alu8 = ((val1-val4)*alu5);
  var alu9 = select(0.0f,alu8,(0.0f<alu8));
  var alu10 = ((val2-val4)*alu5);
  var alu11 = select(0.0f,alu10,(0.0f<alu10));
  var alu12 = ((val3-val4)*alu5);
  var alu13 = select(0.0f,alu12,(0.0f<alu12));
  data0_262144[alu0] = (alu7+val6);
  data0_262144[alu1] = (alu9+val7);
  data0_262144[alu2] = (alu11+val8);
  data0_262144[alu3] = (alu13+val9);
}`;

const r_64_4_16_4_4_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_65536:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_1024:array<f32>;
@compute @workgroup_size(4,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx0 = i32(lindex.x); /* 4 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(lidx0);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var cast1 = bitcast<u32>(Lidx0);
    var alu17 = (alu0+bitcast<i32>((cast1<<14u)));
    var val0 = data1_262144[alu17];
    var val1 = data1_262144[(alu17+1)];
    var val2 = data1_262144[(alu17+12288)];
    var val3 = data1_262144[(alu17+12289)];
    var val4 = data1_262144[(alu17+12290)];
    var val5 = data1_262144[(alu17+12291)];
    var val6 = data1_262144[(alu17+2)];
    var val7 = data1_262144[(alu17+3)];
    var val8 = data1_262144[(alu17+4096)];
    var val9 = data1_262144[(alu17+4097)];
    var val10 = data1_262144[(alu17+4098)];
    var val11 = data1_262144[(alu17+4099)];
    var val12 = data1_262144[(alu17+8192)];
    var val13 = data1_262144[(alu17+8193)];
    var val14 = data1_262144[(alu17+8194)];
    var val15 = data1_262144[(alu17+8195)];
    var alu18 = (bitcast<i32>((cast0<<8u))+bitcast<i32>((cast1<<2u)));
    var val16 = data2_1024[alu18];
    var val17 = data2_1024[(alu18+1)];
    var val18 = data2_1024[(alu18+128)];
    var val19 = data2_1024[(alu18+129)];
    var val20 = data2_1024[(alu18+130)];
    var val21 = data2_1024[(alu18+131)];
    var val22 = data2_1024[(alu18+192)];
    var val23 = data2_1024[(alu18+193)];
    var val24 = data2_1024[(alu18+194)];
    var val25 = data2_1024[(alu18+195)];
    var val26 = data2_1024[(alu18+2)];
    var val27 = data2_1024[(alu18+3)];
    var val28 = data2_1024[(alu18+64)];
    var val29 = data2_1024[(alu18+65)];
    var val30 = data2_1024[(alu18+66)];
    var val31 = data2_1024[(alu18+67)];
    buf0[0] = (buf0[0]+(val0*val16)+(val8*val17)+(val12*val26)+(val2*val27));
    buf0[1] = (buf0[1]+(val0*val28)+(val8*val29)+(val12*val30)+(val2*val31));
    buf0[10] = (buf0[10]+(val6*val18)+(val10*val19)+(val14*val20)+(val4*val21));
    buf0[11] = (buf0[11]+(val6*val22)+(val10*val23)+(val14*val24)+(val4*val25));
    buf0[12] = (buf0[12]+(val7*val16)+(val11*val17)+(val15*val26)+(val5*val27));
    buf0[13] = (buf0[13]+(val7*val28)+(val11*val29)+(val15*val30)+(val5*val31));
    buf0[14] = (buf0[14]+(val7*val18)+(val11*val19)+(val15*val20)+(val5*val21));
    buf0[15] = (buf0[15]+(val7*val22)+(val11*val23)+(val15*val24)+(val5*val25));
    buf0[2] = (buf0[2]+(val0*val18)+(val8*val19)+(val12*val20)+(val2*val21));
    buf0[3] = (buf0[3]+(val0*val22)+(val8*val23)+(val12*val24)+(val2*val25));
    buf0[4] = (buf0[4]+(val1*val16)+(val9*val17)+(val13*val26)+(val3*val27));
    buf0[5] = (buf0[5]+(val1*val28)+(val9*val29)+(val13*val30)+(val3*val31));
    buf0[6] = (buf0[6]+(val1*val18)+(val9*val19)+(val13*val20)+(val3*val21));
    buf0[7] = (buf0[7]+(val1*val22)+(val9*val23)+(val13*val24)+(val3*val25));
    buf0[8] = (buf0[8]+(val6*val16)+(val10*val17)+(val14*val26)+(val4*val27));
    buf0[9] = (buf0[9]+(val6*val28)+(val10*val29)+(val14*val30)+(val4*val31));
  }
  var alu36 = (alu0+bitcast<i32>((cast0<<14u)));
  data0_65536[alu36] = buf0[0];
  data0_65536[(alu36+1)] = buf0[4];
  data0_65536[(alu36+12288)] = buf0[3];
  data0_65536[(alu36+12289)] = buf0[7];
  data0_65536[(alu36+12290)] = buf0[11];
  data0_65536[(alu36+12291)] = buf0[15];
  data0_65536[(alu36+2)] = buf0[8];
  data0_65536[(alu36+3)] = buf0[12];
  data0_65536[(alu36+4096)] = buf0[1];
  data0_65536[(alu36+4097)] = buf0[5];
  data0_65536[(alu36+4098)] = buf0[9];
  data0_65536[(alu36+4099)] = buf0[13];
  data0_65536[(alu36+8192)] = buf0[2];
  data0_65536[(alu36+8193)] = buf0[6];
  data0_65536[(alu36+8194)] = buf0[10];
  data0_65536[(alu36+8195)] = buf0[14];
}`;

const r_16_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_65536[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val1 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = (buf1[0]*0.000244140625f);
  }
}`;

const r_16_16_256_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var val0 = data2_16[gidx0];
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_65536[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = sqrt(((buf1[0]*0.000244140625f)+9.999999747378752e-06f));
  }
}`;

const r_4_32_2_16_8_4_4_16_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_524288:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_65536:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_6912:array<f32>;
@compute @workgroup_size(16,8) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 2 */
  var gidx1 = i32(gindex.y); /* 32 */
  var gidx2 = i32(gindex.z); /* 4 */
  var lidx0 = i32(lindex.x); /* 16 */
  var lidx1 = i32(lindex.y); /* 8 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((cast0<<7u));
  var cast2 = bitcast<u32>(lidx1);
  var cast3 = bitcast<i32>((cast2<<1u));
  var alu0 = (lidx0+1);
  var alu1 = (bitcast<i32>((cast0<<4u))+lidx0);
  var alu2 = (lidx1<7);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = (alu1<30);
  var alu5 = (alu1<31);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var val0 = data2_16[Lidx0];
    var val1 = data3_16[Lidx0];
    var cast4 = bitcast<i32>((bitcast<u32>(Lidx0)<<12u));
    var alu22 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu23 = (gidx1+Lidx1);
      var alu24 = (alu23+1);
      var cast5 = bitcast<i32>((bitcast<u32>((alu24>>1u))<<8u));
      var alu25 = (bitcast<i32>((bitcast<u32>((lidx0>>1u))<<4u))+cast1+cast3+cast5+cast4);
      var alu26 = ((0<alu23)&(alu23<32));
      var val2 = select(0.0f, data1_65536[(alu25+i32(-254))], (alu2&alu5&alu26));
      var alu27 = (alu5&alu26);
      var val3 = select(0.0f, data1_65536[(alu25+i32(-255))], alu27);
      var val4 = select(0.0f, data1_65536[(alu25+i32(-256))], alu27);
      var alu28 = (bitcast<i32>((bitcast<u32>((alu0>>1u))<<4u))+cast1+cast3+cast5+cast4);
      var val5 = select(0.0f, data1_65536[(alu28+i32(-254))], (alu2&alu4&alu26));
      var alu29 = (alu4&alu26);
      var val6 = select(0.0f, data1_65536[(alu28+i32(-255))], alu29);
      var val7 = select(0.0f, data1_65536[(alu28+i32(-256))], alu29);
      var val8 = select(0.0f, data1_65536[(alu28+i32(-270))], (alu2&alu3&alu26));
      var alu30 = (alu3&alu26);
      var val9 = select(0.0f, data1_65536[(alu28+i32(-271))], alu30);
      var val10 = select(0.0f, data1_65536[(alu28+i32(-272))], alu30);
      var alu31 = ((gidx2*108)+(Lidx1*i32(-9))+(Lidx0*432));
      var val11 = data4_6912[(alu31+100)];
      var val12 = data4_6912[(alu31+101)];
      var val13 = data4_6912[(alu31+102)];
      var val14 = data4_6912[(alu31+103)];
      var val15 = data4_6912[(alu31+104)];
      var val16 = data4_6912[(alu31+105)];
      var val17 = data4_6912[(alu31+106)];
      var val18 = data4_6912[(alu31+107)];
      var val19 = data4_6912[(alu31+18)];
      var val20 = data4_6912[(alu31+19)];
      var val21 = data4_6912[(alu31+20)];
      var val22 = data4_6912[(alu31+21)];
      var val23 = data4_6912[(alu31+22)];
      var val24 = data4_6912[(alu31+23)];
      var val25 = data4_6912[(alu31+24)];
      var val26 = data4_6912[(alu31+25)];
      var val27 = data4_6912[(alu31+26)];
      var val28 = data4_6912[(alu31+45)];
      var val29 = data4_6912[(alu31+46)];
      var val30 = data4_6912[(alu31+47)];
      var val31 = data4_6912[(alu31+48)];
      var val32 = data4_6912[(alu31+49)];
      var val33 = data4_6912[(alu31+50)];
      var val34 = data4_6912[(alu31+51)];
      var val35 = data4_6912[(alu31+52)];
      var val36 = data4_6912[(alu31+53)];
      var val37 = data4_6912[(alu31+72)];
      var val38 = data4_6912[(alu31+73)];
      var val39 = data4_6912[(alu31+74)];
      var val40 = data4_6912[(alu31+75)];
      var val41 = data4_6912[(alu31+76)];
      var val42 = data4_6912[(alu31+77)];
      var val43 = data4_6912[(alu31+78)];
      var val44 = data4_6912[(alu31+79)];
      var val45 = data4_6912[(alu31+80)];
      var val46 = data4_6912[(alu31+99)];
      var alu32 = ((val4-val0)*alu22);
      var alu33 = ((val10-val0)*alu22);
      var alu34 = ((alu24&1)<1);
      var alu35 = (alu34&((alu0&1)<1));
      var alu36 = (alu26&alu3);
      var alu37 = (alu36&alu35);
      var alu38 = select(0.0f,alu33,(0.0f<alu33));
      var alu39 = select(0.0f,alu38,alu37);
      var alu40 = (alu34&((lidx0&1)<1));
      var alu41 = (alu26&alu5);
      var alu42 = (alu41&alu40);
      var alu43 = select(0.0f,alu32,(0.0f<alu32));
      var alu44 = select(0.0f,alu43,alu42);
      var alu45 = ((val7-val0)*alu22);
      var alu46 = (alu26&alu4);
      var alu47 = (alu46&alu35);
      var alu48 = select(0.0f,alu45,(0.0f<alu45));
      var alu49 = select(0.0f,alu48,alu47);
      var alu50 = ((val3-val0)*alu22);
      var alu51 = ((val9-val0)*alu22);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu37);
      var alu54 = select(0.0f,alu50,(0.0f<alu50));
      var alu55 = select(0.0f,alu54,alu42);
      var alu56 = ((val6-val0)*alu22);
      var alu57 = select(0.0f,alu56,(0.0f<alu56));
      var alu58 = select(0.0f,alu57,alu47);
      var alu59 = ((val8-val0)*alu22);
      var alu60 = select(0.0f,alu59,(0.0f<alu59));
      var alu61 = select(0.0f,alu60,(alu36&alu2&alu35));
      var alu62 = ((val2-val0)*alu22);
      var alu63 = select(0.0f,alu62,(0.0f<alu62));
      var alu64 = select(0.0f,alu63,(alu41&alu2&alu40));
      var alu65 = ((val5-val0)*alu22);
      var alu66 = select(0.0f,alu65,(0.0f<alu65));
      var alu67 = select(0.0f,alu66,(alu46&alu2&alu35));
      buf0[0] = (buf0[0]+(alu39*val26)+(alu44*val23)+(alu49*val20));
      buf0[1] = (buf0[1]+(alu39*val35)+(alu44*val32)+(alu49*val29));
      buf0[10] = (buf0[10]+(alu53*val44)+(alu55*val41)+(alu58*val38));
      buf0[11] = (buf0[11]+(alu53*val17)+(alu55*val14)+(alu58*val11));
      buf0[12] = (buf0[12]+(alu53*val27)+(alu61*val25)+(alu55*val24)+(alu64*val22)+(alu58*val21)+(alu67*val19));
      buf0[13] = (buf0[13]+(alu53*val36)+(alu61*val34)+(alu55*val33)+(alu64*val31)+(alu58*val30)+(alu67*val28));
      buf0[14] = (buf0[14]+(alu53*val45)+(alu61*val43)+(alu55*val42)+(alu64*val40)+(alu58*val39)+(alu67*val37));
      buf0[15] = (buf0[15]+(alu53*val18)+(alu61*val16)+(alu55*val15)+(alu64*val13)+(alu58*val12)+(alu67*val46));
      buf0[2] = (buf0[2]+(alu39*val44)+(alu44*val41)+(alu49*val38));
      buf0[3] = (buf0[3]+(alu39*val17)+(alu44*val14)+(alu49*val11));
      buf0[4] = (buf0[4]+(alu39*val27)+(alu53*val25)+(alu44*val24)+(alu55*val22)+(alu49*val21)+(alu58*val19));
      buf0[5] = (buf0[5]+(alu39*val36)+(alu53*val34)+(alu44*val33)+(alu55*val31)+(alu49*val30)+(alu58*val28));
      buf0[6] = (buf0[6]+(alu39*val45)+(alu53*val43)+(alu44*val42)+(alu55*val40)+(alu49*val39)+(alu58*val37));
      buf0[7] = (buf0[7]+(alu39*val18)+(alu53*val16)+(alu44*val15)+(alu55*val13)+(alu49*val12)+(alu58*val46));
      buf0[8] = (buf0[8]+(alu53*val26)+(alu55*val23)+(alu58*val20));
      buf0[9] = (buf0[9]+(alu53*val35)+(alu55*val32)+(alu58*val29));
    }
  }
  var alu86 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<5u))+bitcast<i32>((cast2<<2u))+bitcast<i32>((bitcast<u32>(gidx1)<<10u))+bitcast<i32>((bitcast<u32>(gidx2)<<17u)));
  data0_524288[alu86] = buf0[0];
  data0_524288[(alu86+1)] = buf0[4];
  data0_524288[(alu86+2)] = buf0[8];
  data0_524288[(alu86+3)] = buf0[12];
  data0_524288[(alu86+32768)] = buf0[1];
  data0_524288[(alu86+32769)] = buf0[5];
  data0_524288[(alu86+32770)] = buf0[9];
  data0_524288[(alu86+32771)] = buf0[13];
  data0_524288[(alu86+65536)] = buf0[2];
  data0_524288[(alu86+65537)] = buf0[6];
  data0_524288[(alu86+65538)] = buf0[10];
  data0_524288[(alu86+65539)] = buf0[14];
  data0_524288[(alu86+98304)] = buf0[3];
  data0_524288[(alu86+98305)] = buf0[7];
  data0_524288[(alu86+98306)] = buf0[11];
  data0_524288[(alu86+98307)] = buf0[15];
}`;

const r_512_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_512:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_524288:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val0 = data1_524288[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_512[gidx0] = buf1[0];
  }
}`;

const r_16_16_2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_512:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_512[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = (buf1[0]*3.0517578125e-05f);
  }
}`;

const r_16_32_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_512:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_524288:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 16 */
  var val0 = data2_16[gidx1];
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val1 = data1_524288[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u))+bitcast<i32>((cast0<<15u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_512[(bitcast<i32>((cast0<<5u))+gidx0)] = buf1[0];
  }
}`;

const r_16_16_2_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_16:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_512:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 16 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_512[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_16[gidx0] = sqrt(((buf1[0]*3.0517578125e-05f)+9.999999747378752e-06f));
  }
}`;

const r_512_8_16_4_4_16 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_524288:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_512:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var val0 = data1_524288[alu0];
  var val1 = data1_524288[(alu0+1)];
  var val2 = data1_524288[(alu0+131072)];
  var val3 = data1_524288[(alu0+131073)];
  var val4 = data1_524288[(alu0+131074)];
  var val5 = data1_524288[(alu0+131075)];
  var val6 = data1_524288[(alu0+163840)];
  var val7 = data1_524288[(alu0+163841)];
  var val8 = data1_524288[(alu0+163842)];
  var val9 = data1_524288[(alu0+163843)];
  var val10 = data1_524288[(alu0+196608)];
  var val11 = data1_524288[(alu0+196609)];
  var val12 = data1_524288[(alu0+196610)];
  var val13 = data1_524288[(alu0+196611)];
  var val14 = data1_524288[(alu0+2)];
  var val15 = data1_524288[(alu0+229376)];
  var val16 = data1_524288[(alu0+229377)];
  var val17 = data1_524288[(alu0+229378)];
  var val18 = data1_524288[(alu0+229379)];
  var val19 = data1_524288[(alu0+262144)];
  var val20 = data1_524288[(alu0+262145)];
  var val21 = data1_524288[(alu0+262146)];
  var val22 = data1_524288[(alu0+262147)];
  var val23 = data1_524288[(alu0+294912)];
  var val24 = data1_524288[(alu0+294913)];
  var val25 = data1_524288[(alu0+294914)];
  var val26 = data1_524288[(alu0+294915)];
  var val27 = data1_524288[(alu0+3)];
  var val28 = data1_524288[(alu0+32768)];
  var val29 = data1_524288[(alu0+327680)];
  var val30 = data1_524288[(alu0+327681)];
  var val31 = data1_524288[(alu0+327682)];
  var val32 = data1_524288[(alu0+327683)];
  var val33 = data1_524288[(alu0+32769)];
  var val34 = data1_524288[(alu0+32770)];
  var val35 = data1_524288[(alu0+32771)];
  var val36 = data1_524288[(alu0+360448)];
  var val37 = data1_524288[(alu0+360449)];
  var val38 = data1_524288[(alu0+360450)];
  var val39 = data1_524288[(alu0+360451)];
  var val40 = data1_524288[(alu0+393216)];
  var val41 = data1_524288[(alu0+393217)];
  var val42 = data1_524288[(alu0+393218)];
  var val43 = data1_524288[(alu0+393219)];
  var val44 = data1_524288[(alu0+425984)];
  var val45 = data1_524288[(alu0+425985)];
  var val46 = data1_524288[(alu0+425986)];
  var val47 = data1_524288[(alu0+425987)];
  var val48 = data1_524288[(alu0+458752)];
  var val49 = data1_524288[(alu0+458753)];
  var val50 = data1_524288[(alu0+458754)];
  var val51 = data1_524288[(alu0+458755)];
  var val52 = data1_524288[(alu0+491520)];
  var val53 = data1_524288[(alu0+491521)];
  var val54 = data1_524288[(alu0+491522)];
  var val55 = data1_524288[(alu0+491523)];
  var val56 = data1_524288[(alu0+65536)];
  var val57 = data1_524288[(alu0+65537)];
  var val58 = data1_524288[(alu0+65538)];
  var val59 = data1_524288[(alu0+65539)];
  var val60 = data1_524288[(alu0+98304)];
  var val61 = data1_524288[(alu0+98305)];
  var val62 = data1_524288[(alu0+98306)];
  var val63 = data1_524288[(alu0+98307)];
  var val64 = data2_16[0];
  var val65 = data2_16[1];
  var val66 = data2_16[10];
  var val67 = data2_16[11];
  var val68 = data2_16[12];
  var val69 = data2_16[13];
  var val70 = data2_16[14];
  var val71 = data2_16[15];
  var val72 = data2_16[2];
  var val73 = data2_16[3];
  var val74 = data2_16[4];
  var val75 = data2_16[5];
  var val76 = data2_16[6];
  var val77 = data2_16[7];
  var val78 = data2_16[8];
  var val79 = data2_16[9];
  var val80 = data3_16[0];
  var val81 = data3_16[1];
  var val82 = data3_16[10];
  var val83 = data3_16[11];
  var val84 = data3_16[12];
  var val85 = data3_16[13];
  var val86 = data3_16[14];
  var val87 = data3_16[15];
  var val88 = data3_16[2];
  var val89 = data3_16[3];
  var val90 = data3_16[4];
  var val91 = data3_16[5];
  var val92 = data3_16[6];
  var val93 = data3_16[7];
  var val94 = data3_16[8];
  var val95 = data3_16[9];
  var lidx0 = i32(lindex.x); /* 8 */
  var cast0 = bitcast<u32>(lidx0);
  var cast1 = bitcast<i32>((cast0<<6u));
  var val96 = data4_512[cast1];
  var val97 = data4_512[(cast1+1)];
  var val98 = data4_512[(cast1+10)];
  var val99 = data4_512[(cast1+11)];
  var val100 = data4_512[(cast1+12)];
  var val101 = data4_512[(cast1+13)];
  var val102 = data4_512[(cast1+14)];
  var val103 = data4_512[(cast1+15)];
  var val104 = data4_512[(cast1+16)];
  var val105 = data4_512[(cast1+17)];
  var val106 = data4_512[(cast1+18)];
  var val107 = data4_512[(cast1+19)];
  var val108 = data4_512[(cast1+2)];
  var val109 = data4_512[(cast1+20)];
  var val110 = data4_512[(cast1+21)];
  var val111 = data4_512[(cast1+22)];
  var val112 = data4_512[(cast1+23)];
  var val113 = data4_512[(cast1+24)];
  var val114 = data4_512[(cast1+25)];
  var val115 = data4_512[(cast1+26)];
  var val116 = data4_512[(cast1+27)];
  var val117 = data4_512[(cast1+28)];
  var val118 = data4_512[(cast1+29)];
  var val119 = data4_512[(cast1+3)];
  var val120 = data4_512[(cast1+30)];
  var val121 = data4_512[(cast1+31)];
  var val122 = data4_512[(cast1+32)];
  var val123 = data4_512[(cast1+33)];
  var val124 = data4_512[(cast1+34)];
  var val125 = data4_512[(cast1+35)];
  var val126 = data4_512[(cast1+36)];
  var val127 = data4_512[(cast1+37)];
  var val128 = data4_512[(cast1+38)];
  var val129 = data4_512[(cast1+39)];
  var val130 = data4_512[(cast1+4)];
  var val131 = data4_512[(cast1+40)];
  var val132 = data4_512[(cast1+41)];
  var val133 = data4_512[(cast1+42)];
  var val134 = data4_512[(cast1+43)];
  var val135 = data4_512[(cast1+44)];
  var val136 = data4_512[(cast1+45)];
  var val137 = data4_512[(cast1+46)];
  var val138 = data4_512[(cast1+47)];
  var val139 = data4_512[(cast1+48)];
  var val140 = data4_512[(cast1+49)];
  var val141 = data4_512[(cast1+5)];
  var val142 = data4_512[(cast1+50)];
  var val143 = data4_512[(cast1+51)];
  var val144 = data4_512[(cast1+52)];
  var val145 = data4_512[(cast1+53)];
  var val146 = data4_512[(cast1+54)];
  var val147 = data4_512[(cast1+55)];
  var val148 = data4_512[(cast1+56)];
  var val149 = data4_512[(cast1+57)];
  var val150 = data4_512[(cast1+58)];
  var val151 = data4_512[(cast1+59)];
  var val152 = data4_512[(cast1+6)];
  var val153 = data4_512[(cast1+60)];
  var val154 = data4_512[(cast1+61)];
  var val155 = data4_512[(cast1+62)];
  var val156 = data4_512[(cast1+63)];
  var val157 = data4_512[(cast1+7)];
  var val158 = data4_512[(cast1+8)];
  var val159 = data4_512[(cast1+9)];
  var alu1 = (alu0+bitcast<i32>((cast0<<17u)));
  var alu2 = (1/val80);
  var alu3 = (1/val81);
  var alu4 = (1/val82);
  var alu5 = (1/val83);
  var alu6 = (1/val84);
  var alu7 = (1/val85);
  var alu8 = (1/val86);
  var alu9 = (1/val87);
  var alu10 = (1/val88);
  var alu11 = (1/val89);
  var alu12 = (1/val90);
  var alu13 = (1/val91);
  var alu14 = (1/val92);
  var alu15 = (1/val93);
  var alu16 = (1/val94);
  var alu17 = (1/val95);
  var alu18 = ((val0-val64)*alu2);
  var alu19 = ((val28-val65)*alu3);
  var alu20 = select(0.0f,alu18,(0.0f<alu18));
  var alu21 = select(0.0f,alu19,(0.0f<alu19));
  var alu22 = ((val56-val72)*alu10);
  var alu23 = select(0.0f,alu22,(0.0f<alu22));
  var alu24 = ((val60-val73)*alu11);
  var alu25 = select(0.0f,alu24,(0.0f<alu24));
  var alu26 = ((val2-val74)*alu12);
  var alu27 = select(0.0f,alu26,(0.0f<alu26));
  var alu28 = ((val6-val75)*alu13);
  var alu29 = select(0.0f,alu28,(0.0f<alu28));
  var alu30 = ((val10-val76)*alu14);
  var alu31 = select(0.0f,alu30,(0.0f<alu30));
  var alu32 = ((val15-val77)*alu15);
  var alu33 = select(0.0f,alu32,(0.0f<alu32));
  var alu34 = ((val19-val78)*alu16);
  var alu35 = select(0.0f,alu34,(0.0f<alu34));
  var alu36 = ((val23-val79)*alu17);
  var alu37 = select(0.0f,alu36,(0.0f<alu36));
  var alu38 = ((val29-val66)*alu4);
  var alu39 = select(0.0f,alu38,(0.0f<alu38));
  var alu40 = ((val36-val67)*alu5);
  var alu41 = select(0.0f,alu40,(0.0f<alu40));
  var alu42 = ((val40-val68)*alu6);
  var alu43 = select(0.0f,alu42,(0.0f<alu42));
  var alu44 = ((val44-val69)*alu7);
  var alu45 = select(0.0f,alu44,(0.0f<alu44));
  var alu46 = ((val48-val70)*alu8);
  var alu47 = select(0.0f,alu46,(0.0f<alu46));
  var alu48 = ((val52-val71)*alu9);
  var alu49 = select(0.0f,alu48,(0.0f<alu48));
  var alu50 = ((val1-val64)*alu2);
  var alu51 = ((val33-val65)*alu3);
  var alu52 = select(0.0f,alu50,(0.0f<alu50));
  var alu53 = select(0.0f,alu51,(0.0f<alu51));
  var alu54 = ((val57-val72)*alu10);
  var alu55 = select(0.0f,alu54,(0.0f<alu54));
  var alu56 = ((val61-val73)*alu11);
  var alu57 = select(0.0f,alu56,(0.0f<alu56));
  var alu58 = ((val3-val74)*alu12);
  var alu59 = select(0.0f,alu58,(0.0f<alu58));
  var alu60 = ((val7-val75)*alu13);
  var alu61 = select(0.0f,alu60,(0.0f<alu60));
  var alu62 = ((val11-val76)*alu14);
  var alu63 = select(0.0f,alu62,(0.0f<alu62));
  var alu64 = ((val16-val77)*alu15);
  var alu65 = select(0.0f,alu64,(0.0f<alu64));
  var alu66 = ((val20-val78)*alu16);
  var alu67 = select(0.0f,alu66,(0.0f<alu66));
  var alu68 = ((val24-val79)*alu17);
  var alu69 = select(0.0f,alu68,(0.0f<alu68));
  var alu70 = ((val30-val66)*alu4);
  var alu71 = select(0.0f,alu70,(0.0f<alu70));
  var alu72 = ((val37-val67)*alu5);
  var alu73 = select(0.0f,alu72,(0.0f<alu72));
  var alu74 = ((val41-val68)*alu6);
  var alu75 = select(0.0f,alu74,(0.0f<alu74));
  var alu76 = ((val45-val69)*alu7);
  var alu77 = select(0.0f,alu76,(0.0f<alu76));
  var alu78 = ((val49-val70)*alu8);
  var alu79 = select(0.0f,alu78,(0.0f<alu78));
  var alu80 = ((val53-val71)*alu9);
  var alu81 = select(0.0f,alu80,(0.0f<alu80));
  var alu82 = ((val14-val64)*alu2);
  var alu83 = ((val34-val65)*alu3);
  var alu84 = select(0.0f,alu82,(0.0f<alu82));
  var alu85 = select(0.0f,alu83,(0.0f<alu83));
  var alu86 = ((val58-val72)*alu10);
  var alu87 = select(0.0f,alu86,(0.0f<alu86));
  var alu88 = ((val62-val73)*alu11);
  var alu89 = select(0.0f,alu88,(0.0f<alu88));
  var alu90 = ((val4-val74)*alu12);
  var alu91 = select(0.0f,alu90,(0.0f<alu90));
  var alu92 = ((val8-val75)*alu13);
  var alu93 = select(0.0f,alu92,(0.0f<alu92));
  var alu94 = ((val12-val76)*alu14);
  var alu95 = select(0.0f,alu94,(0.0f<alu94));
  var alu96 = ((val17-val77)*alu15);
  var alu97 = select(0.0f,alu96,(0.0f<alu96));
  var alu98 = ((val21-val78)*alu16);
  var alu99 = select(0.0f,alu98,(0.0f<alu98));
  var alu100 = ((val25-val79)*alu17);
  var alu101 = select(0.0f,alu100,(0.0f<alu100));
  var alu102 = ((val31-val66)*alu4);
  var alu103 = select(0.0f,alu102,(0.0f<alu102));
  var alu104 = ((val38-val67)*alu5);
  var alu105 = select(0.0f,alu104,(0.0f<alu104));
  var alu106 = ((val42-val68)*alu6);
  var alu107 = select(0.0f,alu106,(0.0f<alu106));
  var alu108 = ((val46-val69)*alu7);
  var alu109 = select(0.0f,alu108,(0.0f<alu108));
  var alu110 = ((val50-val70)*alu8);
  var alu111 = select(0.0f,alu110,(0.0f<alu110));
  var alu112 = ((val54-val71)*alu9);
  var alu113 = select(0.0f,alu112,(0.0f<alu112));
  var alu114 = ((val27-val64)*alu2);
  var alu115 = ((val35-val65)*alu3);
  var alu116 = select(0.0f,alu114,(0.0f<alu114));
  var alu117 = select(0.0f,alu115,(0.0f<alu115));
  var alu118 = ((val59-val72)*alu10);
  var alu119 = select(0.0f,alu118,(0.0f<alu118));
  var alu120 = ((val63-val73)*alu11);
  var alu121 = select(0.0f,alu120,(0.0f<alu120));
  var alu122 = ((val5-val74)*alu12);
  var alu123 = select(0.0f,alu122,(0.0f<alu122));
  var alu124 = ((val9-val75)*alu13);
  var alu125 = select(0.0f,alu124,(0.0f<alu124));
  var alu126 = ((val13-val76)*alu14);
  var alu127 = select(0.0f,alu126,(0.0f<alu126));
  var alu128 = ((val18-val77)*alu15);
  var alu129 = select(0.0f,alu128,(0.0f<alu128));
  var alu130 = ((val22-val78)*alu16);
  var alu131 = select(0.0f,alu130,(0.0f<alu130));
  var alu132 = ((val26-val79)*alu17);
  var alu133 = select(0.0f,alu132,(0.0f<alu132));
  var alu134 = ((val32-val66)*alu4);
  var alu135 = select(0.0f,alu134,(0.0f<alu134));
  var alu136 = ((val39-val67)*alu5);
  var alu137 = select(0.0f,alu136,(0.0f<alu136));
  var alu138 = ((val43-val68)*alu6);
  var alu139 = select(0.0f,alu138,(0.0f<alu138));
  var alu140 = ((val47-val69)*alu7);
  var alu141 = select(0.0f,alu140,(0.0f<alu140));
  var alu142 = ((val51-val70)*alu8);
  var alu143 = select(0.0f,alu142,(0.0f<alu142));
  var alu144 = ((val55-val71)*alu9);
  var alu145 = select(0.0f,alu144,(0.0f<alu144));
  data0_1048576[alu1] = ((alu20*val96)+(alu21*val97)+(alu23*val108)+(alu25*val119)+(alu27*val130)+(alu29*val141)+(alu31*val152)+(alu33*val157)+(alu35*val158)+(alu37*val159)+(alu39*val98)+(alu41*val99)+(alu43*val100)+(alu45*val101)+(alu47*val102)+(alu49*val103));
  data0_1048576[(alu1+1)] = ((alu52*val96)+(alu53*val97)+(alu55*val108)+(alu57*val119)+(alu59*val130)+(alu61*val141)+(alu63*val152)+(alu65*val157)+(alu67*val158)+(alu69*val159)+(alu71*val98)+(alu73*val99)+(alu75*val100)+(alu77*val101)+(alu79*val102)+(alu81*val103));
  data0_1048576[(alu1+2)] = ((alu84*val96)+(alu85*val97)+(alu87*val108)+(alu89*val119)+(alu91*val130)+(alu93*val141)+(alu95*val152)+(alu97*val157)+(alu99*val158)+(alu101*val159)+(alu103*val98)+(alu105*val99)+(alu107*val100)+(alu109*val101)+(alu111*val102)+(alu113*val103));
  data0_1048576[(alu1+3)] = ((alu116*val96)+(alu117*val97)+(alu119*val108)+(alu121*val119)+(alu123*val130)+(alu125*val141)+(alu127*val152)+(alu129*val157)+(alu131*val158)+(alu133*val159)+(alu135*val98)+(alu137*val99)+(alu139*val100)+(alu141*val101)+(alu143*val102)+(alu145*val103));
  data0_1048576[(alu1+32768)] = ((alu20*val104)+(alu21*val105)+(alu23*val106)+(alu25*val107)+(alu27*val109)+(alu29*val110)+(alu31*val111)+(alu33*val112)+(alu35*val113)+(alu37*val114)+(alu39*val115)+(alu41*val116)+(alu43*val117)+(alu45*val118)+(alu47*val120)+(alu49*val121));
  data0_1048576[(alu1+32769)] = ((alu52*val104)+(alu53*val105)+(alu55*val106)+(alu57*val107)+(alu59*val109)+(alu61*val110)+(alu63*val111)+(alu65*val112)+(alu67*val113)+(alu69*val114)+(alu71*val115)+(alu73*val116)+(alu75*val117)+(alu77*val118)+(alu79*val120)+(alu81*val121));
  data0_1048576[(alu1+32770)] = ((alu84*val104)+(alu85*val105)+(alu87*val106)+(alu89*val107)+(alu91*val109)+(alu93*val110)+(alu95*val111)+(alu97*val112)+(alu99*val113)+(alu101*val114)+(alu103*val115)+(alu105*val116)+(alu107*val117)+(alu109*val118)+(alu111*val120)+(alu113*val121));
  data0_1048576[(alu1+32771)] = ((alu116*val104)+(alu117*val105)+(alu119*val106)+(alu121*val107)+(alu123*val109)+(alu125*val110)+(alu127*val111)+(alu129*val112)+(alu131*val113)+(alu133*val114)+(alu135*val115)+(alu137*val116)+(alu139*val117)+(alu141*val118)+(alu143*val120)+(alu145*val121));
  data0_1048576[(alu1+65536)] = ((alu20*val122)+(alu21*val123)+(alu23*val124)+(alu25*val125)+(alu27*val126)+(alu29*val127)+(alu31*val128)+(alu33*val129)+(alu35*val131)+(alu37*val132)+(alu39*val133)+(alu41*val134)+(alu43*val135)+(alu45*val136)+(alu47*val137)+(alu49*val138));
  data0_1048576[(alu1+65537)] = ((alu52*val122)+(alu53*val123)+(alu55*val124)+(alu57*val125)+(alu59*val126)+(alu61*val127)+(alu63*val128)+(alu65*val129)+(alu67*val131)+(alu69*val132)+(alu71*val133)+(alu73*val134)+(alu75*val135)+(alu77*val136)+(alu79*val137)+(alu81*val138));
  data0_1048576[(alu1+65538)] = ((alu84*val122)+(alu85*val123)+(alu87*val124)+(alu89*val125)+(alu91*val126)+(alu93*val127)+(alu95*val128)+(alu97*val129)+(alu99*val131)+(alu101*val132)+(alu103*val133)+(alu105*val134)+(alu107*val135)+(alu109*val136)+(alu111*val137)+(alu113*val138));
  data0_1048576[(alu1+65539)] = ((alu116*val122)+(alu117*val123)+(alu119*val124)+(alu121*val125)+(alu123*val126)+(alu125*val127)+(alu127*val128)+(alu129*val129)+(alu131*val131)+(alu133*val132)+(alu135*val133)+(alu137*val134)+(alu139*val135)+(alu141*val136)+(alu143*val137)+(alu145*val138));
  data0_1048576[(alu1+98304)] = ((alu20*val139)+(alu21*val140)+(alu23*val142)+(alu25*val143)+(alu27*val144)+(alu29*val145)+(alu31*val146)+(alu33*val147)+(alu35*val148)+(alu37*val149)+(alu39*val150)+(alu41*val151)+(alu43*val153)+(alu45*val154)+(alu47*val155)+(alu49*val156));
  data0_1048576[(alu1+98305)] = ((alu52*val139)+(alu53*val140)+(alu55*val142)+(alu57*val143)+(alu59*val144)+(alu61*val145)+(alu63*val146)+(alu65*val147)+(alu67*val148)+(alu69*val149)+(alu71*val150)+(alu73*val151)+(alu75*val153)+(alu77*val154)+(alu79*val155)+(alu81*val156));
  data0_1048576[(alu1+98306)] = ((alu84*val139)+(alu85*val140)+(alu87*val142)+(alu89*val143)+(alu91*val144)+(alu93*val145)+(alu95*val146)+(alu97*val147)+(alu99*val148)+(alu101*val149)+(alu103*val150)+(alu105*val151)+(alu107*val153)+(alu109*val154)+(alu111*val155)+(alu113*val156));
  data0_1048576[(alu1+98307)] = ((alu116*val139)+(alu117*val140)+(alu119*val142)+(alu121*val143)+(alu123*val144)+(alu125*val145)+(alu127*val146)+(alu129*val147)+(alu131*val148)+(alu133*val149)+(alu135*val150)+(alu137*val151)+(alu139*val153)+(alu141*val154)+(alu143*val155)+(alu145*val156));
}`;

const E_4_512_8_16_4_v2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_32:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_32:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_1048576:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 512 */
  var gidx1 = i32(gindex.y); /* 4 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<18u))+bitcast<i32>((bitcast<u32>(lidx0)<<15u))));
  var val0 = data1_1048576[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_1048576[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_1048576[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_1048576[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_32[alu4];
  var val5 = data3_32[alu4];
  var val6 = data4_1048576[alu0];
  var val7 = data4_1048576[alu1];
  var val8 = data4_1048576[alu2];
  var val9 = data4_1048576[alu3];
  var alu5 = (1/val5);
  var alu6 = ((val0-val4)*alu5);
  var alu7 = select(0.0f,alu6,(0.0f<alu6));
  var alu8 = ((val1-val4)*alu5);
  var alu9 = select(0.0f,alu8,(0.0f<alu8));
  var alu10 = ((val2-val4)*alu5);
  var alu11 = select(0.0f,alu10,(0.0f<alu10));
  var alu12 = ((val3-val4)*alu5);
  var alu13 = select(0.0f,alu12,(0.0f<alu12));
  data0_1048576[alu0] = (alu7+val6);
  data0_1048576[alu1] = (alu9+val7);
  data0_1048576[alu2] = (alu11+val8);
  data0_1048576[alu3] = (alu13+val9);
}`;

const r_512_2_16_4_4_32 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_262144:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_256:array<f32>;
@compute @workgroup_size(2,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var val0 = data1_1048576[alu0];
  var val1 = data1_1048576[(alu0+1)];
  var val2 = data1_1048576[(alu0+1015808)];
  var val3 = data1_1048576[(alu0+1015809)];
  var val4 = data1_1048576[(alu0+1015810)];
  var val5 = data1_1048576[(alu0+1015811)];
  var val6 = data1_1048576[(alu0+131072)];
  var val7 = data1_1048576[(alu0+131073)];
  var val8 = data1_1048576[(alu0+131074)];
  var val9 = data1_1048576[(alu0+131075)];
  var val10 = data1_1048576[(alu0+163840)];
  var val11 = data1_1048576[(alu0+163841)];
  var val12 = data1_1048576[(alu0+163842)];
  var val13 = data1_1048576[(alu0+163843)];
  var val14 = data1_1048576[(alu0+196608)];
  var val15 = data1_1048576[(alu0+196609)];
  var val16 = data1_1048576[(alu0+196610)];
  var val17 = data1_1048576[(alu0+196611)];
  var val18 = data1_1048576[(alu0+2)];
  var val19 = data1_1048576[(alu0+229376)];
  var val20 = data1_1048576[(alu0+229377)];
  var val21 = data1_1048576[(alu0+229378)];
  var val22 = data1_1048576[(alu0+229379)];
  var val23 = data1_1048576[(alu0+262144)];
  var val24 = data1_1048576[(alu0+262145)];
  var val25 = data1_1048576[(alu0+262146)];
  var val26 = data1_1048576[(alu0+262147)];
  var val27 = data1_1048576[(alu0+294912)];
  var val28 = data1_1048576[(alu0+294913)];
  var val29 = data1_1048576[(alu0+294914)];
  var val30 = data1_1048576[(alu0+294915)];
  var val31 = data1_1048576[(alu0+3)];
  var val32 = data1_1048576[(alu0+32768)];
  var val33 = data1_1048576[(alu0+327680)];
  var val34 = data1_1048576[(alu0+327681)];
  var val35 = data1_1048576[(alu0+327682)];
  var val36 = data1_1048576[(alu0+327683)];
  var val37 = data1_1048576[(alu0+32769)];
  var val38 = data1_1048576[(alu0+32770)];
  var val39 = data1_1048576[(alu0+32771)];
  var val40 = data1_1048576[(alu0+360448)];
  var val41 = data1_1048576[(alu0+360449)];
  var val42 = data1_1048576[(alu0+360450)];
  var val43 = data1_1048576[(alu0+360451)];
  var val44 = data1_1048576[(alu0+393216)];
  var val45 = data1_1048576[(alu0+393217)];
  var val46 = data1_1048576[(alu0+393218)];
  var val47 = data1_1048576[(alu0+393219)];
  var val48 = data1_1048576[(alu0+425984)];
  var val49 = data1_1048576[(alu0+425985)];
  var val50 = data1_1048576[(alu0+425986)];
  var val51 = data1_1048576[(alu0+425987)];
  var val52 = data1_1048576[(alu0+458752)];
  var val53 = data1_1048576[(alu0+458753)];
  var val54 = data1_1048576[(alu0+458754)];
  var val55 = data1_1048576[(alu0+458755)];
  var val56 = data1_1048576[(alu0+491520)];
  var val57 = data1_1048576[(alu0+491521)];
  var val58 = data1_1048576[(alu0+491522)];
  var val59 = data1_1048576[(alu0+491523)];
  var val60 = data1_1048576[(alu0+524288)];
  var val61 = data1_1048576[(alu0+524289)];
  var val62 = data1_1048576[(alu0+524290)];
  var val63 = data1_1048576[(alu0+524291)];
  var val64 = data1_1048576[(alu0+557056)];
  var val65 = data1_1048576[(alu0+557057)];
  var val66 = data1_1048576[(alu0+557058)];
  var val67 = data1_1048576[(alu0+557059)];
  var val68 = data1_1048576[(alu0+589824)];
  var val69 = data1_1048576[(alu0+589825)];
  var val70 = data1_1048576[(alu0+589826)];
  var val71 = data1_1048576[(alu0+589827)];
  var val72 = data1_1048576[(alu0+622592)];
  var val73 = data1_1048576[(alu0+622593)];
  var val74 = data1_1048576[(alu0+622594)];
  var val75 = data1_1048576[(alu0+622595)];
  var val76 = data1_1048576[(alu0+65536)];
  var val77 = data1_1048576[(alu0+655360)];
  var val78 = data1_1048576[(alu0+655361)];
  var val79 = data1_1048576[(alu0+655362)];
  var val80 = data1_1048576[(alu0+655363)];
  var val81 = data1_1048576[(alu0+65537)];
  var val82 = data1_1048576[(alu0+65538)];
  var val83 = data1_1048576[(alu0+65539)];
  var val84 = data1_1048576[(alu0+688128)];
  var val85 = data1_1048576[(alu0+688129)];
  var val86 = data1_1048576[(alu0+688130)];
  var val87 = data1_1048576[(alu0+688131)];
  var val88 = data1_1048576[(alu0+720896)];
  var val89 = data1_1048576[(alu0+720897)];
  var val90 = data1_1048576[(alu0+720898)];
  var val91 = data1_1048576[(alu0+720899)];
  var val92 = data1_1048576[(alu0+753664)];
  var val93 = data1_1048576[(alu0+753665)];
  var val94 = data1_1048576[(alu0+753666)];
  var val95 = data1_1048576[(alu0+753667)];
  var val96 = data1_1048576[(alu0+786432)];
  var val97 = data1_1048576[(alu0+786433)];
  var val98 = data1_1048576[(alu0+786434)];
  var val99 = data1_1048576[(alu0+786435)];
  var val100 = data1_1048576[(alu0+819200)];
  var val101 = data1_1048576[(alu0+819201)];
  var val102 = data1_1048576[(alu0+819202)];
  var val103 = data1_1048576[(alu0+819203)];
  var val104 = data1_1048576[(alu0+851968)];
  var val105 = data1_1048576[(alu0+851969)];
  var val106 = data1_1048576[(alu0+851970)];
  var val107 = data1_1048576[(alu0+851971)];
  var val108 = data1_1048576[(alu0+884736)];
  var val109 = data1_1048576[(alu0+884737)];
  var val110 = data1_1048576[(alu0+884738)];
  var val111 = data1_1048576[(alu0+884739)];
  var val112 = data1_1048576[(alu0+917504)];
  var val113 = data1_1048576[(alu0+917505)];
  var val114 = data1_1048576[(alu0+917506)];
  var val115 = data1_1048576[(alu0+917507)];
  var val116 = data1_1048576[(alu0+950272)];
  var val117 = data1_1048576[(alu0+950273)];
  var val118 = data1_1048576[(alu0+950274)];
  var val119 = data1_1048576[(alu0+950275)];
  var val120 = data1_1048576[(alu0+98304)];
  var val121 = data1_1048576[(alu0+983040)];
  var val122 = data1_1048576[(alu0+983041)];
  var val123 = data1_1048576[(alu0+983042)];
  var val124 = data1_1048576[(alu0+983043)];
  var val125 = data1_1048576[(alu0+98305)];
  var val126 = data1_1048576[(alu0+98306)];
  var val127 = data1_1048576[(alu0+98307)];
  var lidx0 = i32(lindex.x); /* 2 */
  var cast0 = bitcast<u32>(lidx0);
  var cast1 = bitcast<i32>((cast0<<7u));
  var val128 = data2_256[cast1];
  var val129 = data2_256[(cast1+1)];
  var val130 = data2_256[(cast1+10)];
  var val131 = data2_256[(cast1+100)];
  var val132 = data2_256[(cast1+101)];
  var val133 = data2_256[(cast1+102)];
  var val134 = data2_256[(cast1+103)];
  var val135 = data2_256[(cast1+104)];
  var val136 = data2_256[(cast1+105)];
  var val137 = data2_256[(cast1+106)];
  var val138 = data2_256[(cast1+107)];
  var val139 = data2_256[(cast1+108)];
  var val140 = data2_256[(cast1+109)];
  var val141 = data2_256[(cast1+11)];
  var val142 = data2_256[(cast1+110)];
  var val143 = data2_256[(cast1+111)];
  var val144 = data2_256[(cast1+112)];
  var val145 = data2_256[(cast1+113)];
  var val146 = data2_256[(cast1+114)];
  var val147 = data2_256[(cast1+115)];
  var val148 = data2_256[(cast1+116)];
  var val149 = data2_256[(cast1+117)];
  var val150 = data2_256[(cast1+118)];
  var val151 = data2_256[(cast1+119)];
  var val152 = data2_256[(cast1+12)];
  var val153 = data2_256[(cast1+120)];
  var val154 = data2_256[(cast1+121)];
  var val155 = data2_256[(cast1+122)];
  var val156 = data2_256[(cast1+123)];
  var val157 = data2_256[(cast1+124)];
  var val158 = data2_256[(cast1+125)];
  var val159 = data2_256[(cast1+126)];
  var val160 = data2_256[(cast1+127)];
  var val161 = data2_256[(cast1+13)];
  var val162 = data2_256[(cast1+14)];
  var val163 = data2_256[(cast1+15)];
  var val164 = data2_256[(cast1+16)];
  var val165 = data2_256[(cast1+17)];
  var val166 = data2_256[(cast1+18)];
  var val167 = data2_256[(cast1+19)];
  var val168 = data2_256[(cast1+2)];
  var val169 = data2_256[(cast1+20)];
  var val170 = data2_256[(cast1+21)];
  var val171 = data2_256[(cast1+22)];
  var val172 = data2_256[(cast1+23)];
  var val173 = data2_256[(cast1+24)];
  var val174 = data2_256[(cast1+25)];
  var val175 = data2_256[(cast1+26)];
  var val176 = data2_256[(cast1+27)];
  var val177 = data2_256[(cast1+28)];
  var val178 = data2_256[(cast1+29)];
  var val179 = data2_256[(cast1+3)];
  var val180 = data2_256[(cast1+30)];
  var val181 = data2_256[(cast1+31)];
  var val182 = data2_256[(cast1+32)];
  var val183 = data2_256[(cast1+33)];
  var val184 = data2_256[(cast1+34)];
  var val185 = data2_256[(cast1+35)];
  var val186 = data2_256[(cast1+36)];
  var val187 = data2_256[(cast1+37)];
  var val188 = data2_256[(cast1+38)];
  var val189 = data2_256[(cast1+39)];
  var val190 = data2_256[(cast1+4)];
  var val191 = data2_256[(cast1+40)];
  var val192 = data2_256[(cast1+41)];
  var val193 = data2_256[(cast1+42)];
  var val194 = data2_256[(cast1+43)];
  var val195 = data2_256[(cast1+44)];
  var val196 = data2_256[(cast1+45)];
  var val197 = data2_256[(cast1+46)];
  var val198 = data2_256[(cast1+47)];
  var val199 = data2_256[(cast1+48)];
  var val200 = data2_256[(cast1+49)];
  var val201 = data2_256[(cast1+5)];
  var val202 = data2_256[(cast1+50)];
  var val203 = data2_256[(cast1+51)];
  var val204 = data2_256[(cast1+52)];
  var val205 = data2_256[(cast1+53)];
  var val206 = data2_256[(cast1+54)];
  var val207 = data2_256[(cast1+55)];
  var val208 = data2_256[(cast1+56)];
  var val209 = data2_256[(cast1+57)];
  var val210 = data2_256[(cast1+58)];
  var val211 = data2_256[(cast1+59)];
  var val212 = data2_256[(cast1+6)];
  var val213 = data2_256[(cast1+60)];
  var val214 = data2_256[(cast1+61)];
  var val215 = data2_256[(cast1+62)];
  var val216 = data2_256[(cast1+63)];
  var val217 = data2_256[(cast1+64)];
  var val218 = data2_256[(cast1+65)];
  var val219 = data2_256[(cast1+66)];
  var val220 = data2_256[(cast1+67)];
  var val221 = data2_256[(cast1+68)];
  var val222 = data2_256[(cast1+69)];
  var val223 = data2_256[(cast1+7)];
  var val224 = data2_256[(cast1+70)];
  var val225 = data2_256[(cast1+71)];
  var val226 = data2_256[(cast1+72)];
  var val227 = data2_256[(cast1+73)];
  var val228 = data2_256[(cast1+74)];
  var val229 = data2_256[(cast1+75)];
  var val230 = data2_256[(cast1+76)];
  var val231 = data2_256[(cast1+77)];
  var val232 = data2_256[(cast1+78)];
  var val233 = data2_256[(cast1+79)];
  var val234 = data2_256[(cast1+8)];
  var val235 = data2_256[(cast1+80)];
  var val236 = data2_256[(cast1+81)];
  var val237 = data2_256[(cast1+82)];
  var val238 = data2_256[(cast1+83)];
  var val239 = data2_256[(cast1+84)];
  var val240 = data2_256[(cast1+85)];
  var val241 = data2_256[(cast1+86)];
  var val242 = data2_256[(cast1+87)];
  var val243 = data2_256[(cast1+88)];
  var val244 = data2_256[(cast1+89)];
  var val245 = data2_256[(cast1+9)];
  var val246 = data2_256[(cast1+90)];
  var val247 = data2_256[(cast1+91)];
  var val248 = data2_256[(cast1+92)];
  var val249 = data2_256[(cast1+93)];
  var val250 = data2_256[(cast1+94)];
  var val251 = data2_256[(cast1+95)];
  var val252 = data2_256[(cast1+96)];
  var val253 = data2_256[(cast1+97)];
  var val254 = data2_256[(cast1+98)];
  var val255 = data2_256[(cast1+99)];
  var alu1 = (alu0+bitcast<i32>((cast0<<17u)));
  data0_262144[alu1] = ((val0*val128)+(val32*val129)+(val76*val168)+(val120*val179)+(val6*val190)+(val10*val201)+(val14*val212)+(val19*val223)+(val23*val234)+(val27*val245)+(val33*val130)+(val40*val141)+(val44*val152)+(val48*val161)+(val52*val162)+(val56*val163)+(val60*val164)+(val64*val165)+(val68*val166)+(val72*val167)+(val77*val169)+(val84*val170)+(val88*val171)+(val92*val172)+(val96*val173)+(val100*val174)+(val104*val175)+(val108*val176)+(val112*val177)+(val116*val178)+(val121*val180)+(val2*val181));
  data0_262144[(alu1+1)] = ((val1*val128)+(val37*val129)+(val81*val168)+(val125*val179)+(val7*val190)+(val11*val201)+(val15*val212)+(val20*val223)+(val24*val234)+(val28*val245)+(val34*val130)+(val41*val141)+(val45*val152)+(val49*val161)+(val53*val162)+(val57*val163)+(val61*val164)+(val65*val165)+(val69*val166)+(val73*val167)+(val78*val169)+(val85*val170)+(val89*val171)+(val93*val172)+(val97*val173)+(val101*val174)+(val105*val175)+(val109*val176)+(val113*val177)+(val117*val178)+(val122*val180)+(val3*val181));
  data0_262144[(alu1+2)] = ((val18*val128)+(val38*val129)+(val82*val168)+(val126*val179)+(val8*val190)+(val12*val201)+(val16*val212)+(val21*val223)+(val25*val234)+(val29*val245)+(val35*val130)+(val42*val141)+(val46*val152)+(val50*val161)+(val54*val162)+(val58*val163)+(val62*val164)+(val66*val165)+(val70*val166)+(val74*val167)+(val79*val169)+(val86*val170)+(val90*val171)+(val94*val172)+(val98*val173)+(val102*val174)+(val106*val175)+(val110*val176)+(val114*val177)+(val118*val178)+(val123*val180)+(val4*val181));
  data0_262144[(alu1+3)] = ((val31*val128)+(val39*val129)+(val83*val168)+(val127*val179)+(val9*val190)+(val13*val201)+(val17*val212)+(val22*val223)+(val26*val234)+(val30*val245)+(val36*val130)+(val43*val141)+(val47*val152)+(val51*val161)+(val55*val162)+(val59*val163)+(val63*val164)+(val67*val165)+(val71*val166)+(val75*val167)+(val80*val169)+(val87*val170)+(val91*val171)+(val95*val172)+(val99*val173)+(val103*val174)+(val107*val175)+(val111*val176)+(val115*val177)+(val119*val178)+(val124*val180)+(val5*val181));
  data0_262144[(alu1+32768)] = ((val0*val182)+(val32*val183)+(val76*val184)+(val120*val185)+(val6*val186)+(val10*val187)+(val14*val188)+(val19*val189)+(val23*val191)+(val27*val192)+(val33*val193)+(val40*val194)+(val44*val195)+(val48*val196)+(val52*val197)+(val56*val198)+(val60*val199)+(val64*val200)+(val68*val202)+(val72*val203)+(val77*val204)+(val84*val205)+(val88*val206)+(val92*val207)+(val96*val208)+(val100*val209)+(val104*val210)+(val108*val211)+(val112*val213)+(val116*val214)+(val121*val215)+(val2*val216));
  data0_262144[(alu1+32769)] = ((val1*val182)+(val37*val183)+(val81*val184)+(val125*val185)+(val7*val186)+(val11*val187)+(val15*val188)+(val20*val189)+(val24*val191)+(val28*val192)+(val34*val193)+(val41*val194)+(val45*val195)+(val49*val196)+(val53*val197)+(val57*val198)+(val61*val199)+(val65*val200)+(val69*val202)+(val73*val203)+(val78*val204)+(val85*val205)+(val89*val206)+(val93*val207)+(val97*val208)+(val101*val209)+(val105*val210)+(val109*val211)+(val113*val213)+(val117*val214)+(val122*val215)+(val3*val216));
  data0_262144[(alu1+32770)] = ((val18*val182)+(val38*val183)+(val82*val184)+(val126*val185)+(val8*val186)+(val12*val187)+(val16*val188)+(val21*val189)+(val25*val191)+(val29*val192)+(val35*val193)+(val42*val194)+(val46*val195)+(val50*val196)+(val54*val197)+(val58*val198)+(val62*val199)+(val66*val200)+(val70*val202)+(val74*val203)+(val79*val204)+(val86*val205)+(val90*val206)+(val94*val207)+(val98*val208)+(val102*val209)+(val106*val210)+(val110*val211)+(val114*val213)+(val118*val214)+(val123*val215)+(val4*val216));
  data0_262144[(alu1+32771)] = ((val31*val182)+(val39*val183)+(val83*val184)+(val127*val185)+(val9*val186)+(val13*val187)+(val17*val188)+(val22*val189)+(val26*val191)+(val30*val192)+(val36*val193)+(val43*val194)+(val47*val195)+(val51*val196)+(val55*val197)+(val59*val198)+(val63*val199)+(val67*val200)+(val71*val202)+(val75*val203)+(val80*val204)+(val87*val205)+(val91*val206)+(val95*val207)+(val99*val208)+(val103*val209)+(val107*val210)+(val111*val211)+(val115*val213)+(val119*val214)+(val124*val215)+(val5*val216));
  data0_262144[(alu1+65536)] = ((val0*val217)+(val32*val218)+(val76*val219)+(val120*val220)+(val6*val221)+(val10*val222)+(val14*val224)+(val19*val225)+(val23*val226)+(val27*val227)+(val33*val228)+(val40*val229)+(val44*val230)+(val48*val231)+(val52*val232)+(val56*val233)+(val60*val235)+(val64*val236)+(val68*val237)+(val72*val238)+(val77*val239)+(val84*val240)+(val88*val241)+(val92*val242)+(val96*val243)+(val100*val244)+(val104*val246)+(val108*val247)+(val112*val248)+(val116*val249)+(val121*val250)+(val2*val251));
  data0_262144[(alu1+65537)] = ((val1*val217)+(val37*val218)+(val81*val219)+(val125*val220)+(val7*val221)+(val11*val222)+(val15*val224)+(val20*val225)+(val24*val226)+(val28*val227)+(val34*val228)+(val41*val229)+(val45*val230)+(val49*val231)+(val53*val232)+(val57*val233)+(val61*val235)+(val65*val236)+(val69*val237)+(val73*val238)+(val78*val239)+(val85*val240)+(val89*val241)+(val93*val242)+(val97*val243)+(val101*val244)+(val105*val246)+(val109*val247)+(val113*val248)+(val117*val249)+(val122*val250)+(val3*val251));
  data0_262144[(alu1+65538)] = ((val18*val217)+(val38*val218)+(val82*val219)+(val126*val220)+(val8*val221)+(val12*val222)+(val16*val224)+(val21*val225)+(val25*val226)+(val29*val227)+(val35*val228)+(val42*val229)+(val46*val230)+(val50*val231)+(val54*val232)+(val58*val233)+(val62*val235)+(val66*val236)+(val70*val237)+(val74*val238)+(val79*val239)+(val86*val240)+(val90*val241)+(val94*val242)+(val98*val243)+(val102*val244)+(val106*val246)+(val110*val247)+(val114*val248)+(val118*val249)+(val123*val250)+(val4*val251));
  data0_262144[(alu1+65539)] = ((val31*val217)+(val39*val218)+(val83*val219)+(val127*val220)+(val9*val221)+(val13*val222)+(val17*val224)+(val22*val225)+(val26*val226)+(val30*val227)+(val36*val228)+(val43*val229)+(val47*val230)+(val51*val231)+(val55*val232)+(val59*val233)+(val63*val235)+(val67*val236)+(val71*val237)+(val75*val238)+(val80*val239)+(val87*val240)+(val91*val241)+(val95*val242)+(val99*val243)+(val103*val244)+(val107*val246)+(val111*val247)+(val115*val248)+(val119*val249)+(val124*val250)+(val5*val251));
  data0_262144[(alu1+98304)] = ((val0*val252)+(val32*val253)+(val76*val254)+(val120*val255)+(val6*val131)+(val10*val132)+(val14*val133)+(val19*val134)+(val23*val135)+(val27*val136)+(val33*val137)+(val40*val138)+(val44*val139)+(val48*val140)+(val52*val142)+(val56*val143)+(val60*val144)+(val64*val145)+(val68*val146)+(val72*val147)+(val77*val148)+(val84*val149)+(val88*val150)+(val92*val151)+(val96*val153)+(val100*val154)+(val104*val155)+(val108*val156)+(val112*val157)+(val116*val158)+(val121*val159)+(val2*val160));
  data0_262144[(alu1+98305)] = ((val1*val252)+(val37*val253)+(val81*val254)+(val125*val255)+(val7*val131)+(val11*val132)+(val15*val133)+(val20*val134)+(val24*val135)+(val28*val136)+(val34*val137)+(val41*val138)+(val45*val139)+(val49*val140)+(val53*val142)+(val57*val143)+(val61*val144)+(val65*val145)+(val69*val146)+(val73*val147)+(val78*val148)+(val85*val149)+(val89*val150)+(val93*val151)+(val97*val153)+(val101*val154)+(val105*val155)+(val109*val156)+(val113*val157)+(val117*val158)+(val122*val159)+(val3*val160));
  data0_262144[(alu1+98306)] = ((val18*val252)+(val38*val253)+(val82*val254)+(val126*val255)+(val8*val131)+(val12*val132)+(val16*val133)+(val21*val134)+(val25*val135)+(val29*val136)+(val35*val137)+(val42*val138)+(val46*val139)+(val50*val140)+(val54*val142)+(val58*val143)+(val62*val144)+(val66*val145)+(val70*val146)+(val74*val147)+(val79*val148)+(val86*val149)+(val90*val150)+(val94*val151)+(val98*val153)+(val102*val154)+(val106*val155)+(val110*val156)+(val114*val157)+(val118*val158)+(val123*val159)+(val4*val160));
  data0_262144[(alu1+98307)] = ((val31*val252)+(val39*val253)+(val83*val254)+(val127*val255)+(val9*val131)+(val13*val132)+(val17*val133)+(val22*val134)+(val26*val135)+(val30*val136)+(val36*val137)+(val43*val138)+(val47*val139)+(val51*val140)+(val55*val142)+(val59*val143)+(val63*val144)+(val67*val145)+(val71*val146)+(val75*val147)+(val80*val148)+(val87*val149)+(val91*val150)+(val95*val151)+(val99*val153)+(val103*val154)+(val107*val155)+(val111*val156)+(val115*val157)+(val119*val158)+(val124*val159)+(val5*val160));
}`;

const r_256_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_256:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 256 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val0 = data1_262144[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_256[gidx0] = buf1[0];
  }
}`;

const r_8_16_2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_256:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_256[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = (buf1[0]*3.0517578125e-05f);
  }
}`;

const r_8_32_16_64 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_256:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 8 */
  var val0 = data2_8[gidx1];
  var gidx0 = i32(gindex.x); /* 32 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 64; Lidx0++) {
    var val1 = data1_262144[(bitcast<i32>((bitcast<u32>(lidx0)<<6u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<10u))+bitcast<i32>((cast0<<15u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_256[(bitcast<i32>((cast0<<5u))+gidx0)] = buf1[0];
  }
}`;

const r_8_16_2_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_256:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    var val0 = data1_256[(bitcast<i32>((bitcast<u32>(lidx0)<<1u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<5u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = sqrt(((buf1[0]*3.0517578125e-05f)+9.999999747378752e-06f));
  }
}`;

const r_2_64_8_8_16_4_4_8_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_2097152:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_262144:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_1728:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var gidx2 = i32(gindex.z); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((cast0<<7u));
  var cast2 = bitcast<u32>(lidx1);
  var cast3 = bitcast<i32>((cast2<<1u));
  var alu0 = (lidx0+1);
  var alu1 = (bitcast<i32>((cast0<<3u))+lidx0);
  var alu2 = (lidx1<15);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = (alu1<62);
  var alu5 = (alu1<63);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 8; Lidx0++) {
    var val0 = data2_8[Lidx0];
    var val1 = data3_8[Lidx0];
    var cast4 = bitcast<i32>((bitcast<u32>(Lidx0)<<15u));
    var alu22 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu23 = (gidx1+Lidx1);
      var alu24 = (alu23+1);
      var cast5 = bitcast<i32>((bitcast<u32>((alu24>>1u))<<10u));
      var alu25 = (bitcast<i32>((bitcast<u32>((lidx0>>1u))<<5u))+cast1+cast3+cast5+cast4);
      var alu26 = ((0<alu23)&(alu23<64));
      var val2 = select(0.0f, data1_262144[(alu25+i32(-1022))], (alu2&alu5&alu26));
      var alu27 = (alu5&alu26);
      var val3 = select(0.0f, data1_262144[(alu25+i32(-1023))], alu27);
      var val4 = select(0.0f, data1_262144[(alu25+i32(-1024))], alu27);
      var alu28 = (bitcast<i32>((bitcast<u32>((alu0>>1u))<<5u))+cast1+cast3+cast5+cast4);
      var val5 = select(0.0f, data1_262144[(alu28+i32(-1022))], (alu2&alu4&alu26));
      var alu29 = (alu4&alu26);
      var val6 = select(0.0f, data1_262144[(alu28+i32(-1023))], alu29);
      var val7 = select(0.0f, data1_262144[(alu28+i32(-1024))], alu29);
      var val8 = select(0.0f, data1_262144[(alu28+i32(-1054))], (alu2&alu3&alu26));
      var alu30 = (alu3&alu26);
      var val9 = select(0.0f, data1_262144[(alu28+i32(-1055))], alu30);
      var val10 = select(0.0f, data1_262144[(alu28+i32(-1056))], alu30);
      var alu31 = ((gidx2*108)+(Lidx1*i32(-9))+(Lidx0*216));
      var val11 = data4_1728[(alu31+100)];
      var val12 = data4_1728[(alu31+101)];
      var val13 = data4_1728[(alu31+102)];
      var val14 = data4_1728[(alu31+103)];
      var val15 = data4_1728[(alu31+104)];
      var val16 = data4_1728[(alu31+105)];
      var val17 = data4_1728[(alu31+106)];
      var val18 = data4_1728[(alu31+107)];
      var val19 = data4_1728[(alu31+18)];
      var val20 = data4_1728[(alu31+19)];
      var val21 = data4_1728[(alu31+20)];
      var val22 = data4_1728[(alu31+21)];
      var val23 = data4_1728[(alu31+22)];
      var val24 = data4_1728[(alu31+23)];
      var val25 = data4_1728[(alu31+24)];
      var val26 = data4_1728[(alu31+25)];
      var val27 = data4_1728[(alu31+26)];
      var val28 = data4_1728[(alu31+45)];
      var val29 = data4_1728[(alu31+46)];
      var val30 = data4_1728[(alu31+47)];
      var val31 = data4_1728[(alu31+48)];
      var val32 = data4_1728[(alu31+49)];
      var val33 = data4_1728[(alu31+50)];
      var val34 = data4_1728[(alu31+51)];
      var val35 = data4_1728[(alu31+52)];
      var val36 = data4_1728[(alu31+53)];
      var val37 = data4_1728[(alu31+72)];
      var val38 = data4_1728[(alu31+73)];
      var val39 = data4_1728[(alu31+74)];
      var val40 = data4_1728[(alu31+75)];
      var val41 = data4_1728[(alu31+76)];
      var val42 = data4_1728[(alu31+77)];
      var val43 = data4_1728[(alu31+78)];
      var val44 = data4_1728[(alu31+79)];
      var val45 = data4_1728[(alu31+80)];
      var val46 = data4_1728[(alu31+99)];
      var alu32 = ((val4-val0)*alu22);
      var alu33 = ((val10-val0)*alu22);
      var alu34 = ((alu24&1)<1);
      var alu35 = (alu34&((alu0&1)<1));
      var alu36 = (alu26&alu3);
      var alu37 = (alu36&alu35);
      var alu38 = select(0.0f,alu33,(0.0f<alu33));
      var alu39 = select(0.0f,alu38,alu37);
      var alu40 = (alu34&((lidx0&1)<1));
      var alu41 = (alu26&alu5);
      var alu42 = (alu41&alu40);
      var alu43 = select(0.0f,alu32,(0.0f<alu32));
      var alu44 = select(0.0f,alu43,alu42);
      var alu45 = ((val7-val0)*alu22);
      var alu46 = (alu26&alu4);
      var alu47 = (alu46&alu35);
      var alu48 = select(0.0f,alu45,(0.0f<alu45));
      var alu49 = select(0.0f,alu48,alu47);
      var alu50 = ((val3-val0)*alu22);
      var alu51 = ((val9-val0)*alu22);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu37);
      var alu54 = select(0.0f,alu50,(0.0f<alu50));
      var alu55 = select(0.0f,alu54,alu42);
      var alu56 = ((val6-val0)*alu22);
      var alu57 = select(0.0f,alu56,(0.0f<alu56));
      var alu58 = select(0.0f,alu57,alu47);
      var alu59 = ((val8-val0)*alu22);
      var alu60 = select(0.0f,alu59,(0.0f<alu59));
      var alu61 = select(0.0f,alu60,(alu36&alu2&alu35));
      var alu62 = ((val2-val0)*alu22);
      var alu63 = select(0.0f,alu62,(0.0f<alu62));
      var alu64 = select(0.0f,alu63,(alu41&alu2&alu40));
      var alu65 = ((val5-val0)*alu22);
      var alu66 = select(0.0f,alu65,(0.0f<alu65));
      var alu67 = select(0.0f,alu66,(alu46&alu2&alu35));
      buf0[0] = (buf0[0]+(alu39*val26)+(alu44*val23)+(alu49*val20));
      buf0[1] = (buf0[1]+(alu39*val35)+(alu44*val32)+(alu49*val29));
      buf0[10] = (buf0[10]+(alu53*val44)+(alu55*val41)+(alu58*val38));
      buf0[11] = (buf0[11]+(alu53*val17)+(alu55*val14)+(alu58*val11));
      buf0[12] = (buf0[12]+(alu53*val27)+(alu61*val25)+(alu55*val24)+(alu64*val22)+(alu58*val21)+(alu67*val19));
      buf0[13] = (buf0[13]+(alu53*val36)+(alu61*val34)+(alu55*val33)+(alu64*val31)+(alu58*val30)+(alu67*val28));
      buf0[14] = (buf0[14]+(alu53*val45)+(alu61*val43)+(alu55*val42)+(alu64*val40)+(alu58*val39)+(alu67*val37));
      buf0[15] = (buf0[15]+(alu53*val18)+(alu61*val16)+(alu55*val15)+(alu64*val13)+(alu58*val12)+(alu67*val46));
      buf0[2] = (buf0[2]+(alu39*val44)+(alu44*val41)+(alu49*val38));
      buf0[3] = (buf0[3]+(alu39*val17)+(alu44*val14)+(alu49*val11));
      buf0[4] = (buf0[4]+(alu39*val27)+(alu53*val25)+(alu44*val24)+(alu55*val22)+(alu49*val21)+(alu58*val19));
      buf0[5] = (buf0[5]+(alu39*val36)+(alu53*val34)+(alu44*val33)+(alu55*val31)+(alu49*val30)+(alu58*val28));
      buf0[6] = (buf0[6]+(alu39*val45)+(alu53*val43)+(alu44*val42)+(alu55*val40)+(alu49*val39)+(alu58*val37));
      buf0[7] = (buf0[7]+(alu39*val18)+(alu53*val16)+(alu44*val15)+(alu55*val13)+(alu49*val12)+(alu58*val46));
      buf0[8] = (buf0[8]+(alu53*val26)+(alu55*val23)+(alu58*val20));
      buf0[9] = (buf0[9]+(alu53*val35)+(alu55*val32)+(alu58*val29));
    }
  }
  var alu86 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<6u))+bitcast<i32>((cast2<<2u))+bitcast<i32>((bitcast<u32>(gidx1)<<12u))+bitcast<i32>((bitcast<u32>(gidx2)<<20u)));
  data0_2097152[alu86] = buf0[0];
  data0_2097152[(alu86+1)] = buf0[4];
  data0_2097152[(alu86+2)] = buf0[8];
  data0_2097152[(alu86+262144)] = buf0[1];
  data0_2097152[(alu86+262145)] = buf0[5];
  data0_2097152[(alu86+262146)] = buf0[9];
  data0_2097152[(alu86+262147)] = buf0[13];
  data0_2097152[(alu86+3)] = buf0[12];
  data0_2097152[(alu86+524288)] = buf0[2];
  data0_2097152[(alu86+524289)] = buf0[6];
  data0_2097152[(alu86+524290)] = buf0[10];
  data0_2097152[(alu86+524291)] = buf0[14];
  data0_2097152[(alu86+786432)] = buf0[3];
  data0_2097152[(alu86+786433)] = buf0[7];
  data0_2097152[(alu86+786434)] = buf0[11];
  data0_2097152[(alu86+786435)] = buf0[15];
}`;

const r_512_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_512:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_2097152:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 512 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_2097152[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_512[gidx0] = buf1[0];
  }
}`;

const r_8_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_512:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_512[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = (buf1[0]*3.814697265625e-06f);
  }
}`;

const r_8_64_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_512:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_2097152:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 8 */
  var val0 = data2_8[gidx1];
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_2097152[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u))+bitcast<i32>((cast0<<18u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_512[(bitcast<i32>((cast0<<6u))+gidx0)] = buf1[0];
  }
}`;

const r_8_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_8:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_512:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 8 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_512[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_8[gidx0] = sqrt(((buf1[0]*3.814697265625e-06f)+9.999999747378752e-06f));
  }
}`;

const r_4096_4_16_4_4_8 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_2097152:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_128:array<f32>;
@compute @workgroup_size(4,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var val0 = data1_2097152[alu0];
  var val1 = data1_2097152[(alu0+1)];
  var val2 = data1_2097152[(alu0+1048576)];
  var val3 = data1_2097152[(alu0+1048577)];
  var val4 = data1_2097152[(alu0+1048578)];
  var val5 = data1_2097152[(alu0+1048579)];
  var val6 = data1_2097152[(alu0+1310720)];
  var val7 = data1_2097152[(alu0+1310721)];
  var val8 = data1_2097152[(alu0+1310722)];
  var val9 = data1_2097152[(alu0+1310723)];
  var val10 = data1_2097152[(alu0+1572864)];
  var val11 = data1_2097152[(alu0+1572865)];
  var val12 = data1_2097152[(alu0+1572866)];
  var val13 = data1_2097152[(alu0+1572867)];
  var val14 = data1_2097152[(alu0+1835008)];
  var val15 = data1_2097152[(alu0+1835009)];
  var val16 = data1_2097152[(alu0+1835010)];
  var val17 = data1_2097152[(alu0+1835011)];
  var val18 = data1_2097152[(alu0+2)];
  var val19 = data1_2097152[(alu0+262144)];
  var val20 = data1_2097152[(alu0+262145)];
  var val21 = data1_2097152[(alu0+262146)];
  var val22 = data1_2097152[(alu0+262147)];
  var val23 = data1_2097152[(alu0+3)];
  var val24 = data1_2097152[(alu0+524288)];
  var val25 = data1_2097152[(alu0+524289)];
  var val26 = data1_2097152[(alu0+524290)];
  var val27 = data1_2097152[(alu0+524291)];
  var val28 = data1_2097152[(alu0+786432)];
  var val29 = data1_2097152[(alu0+786433)];
  var val30 = data1_2097152[(alu0+786434)];
  var val31 = data1_2097152[(alu0+786435)];
  var val32 = data2_8[0];
  var val33 = data2_8[1];
  var val34 = data2_8[2];
  var val35 = data2_8[3];
  var val36 = data2_8[4];
  var val37 = data2_8[5];
  var val38 = data2_8[6];
  var val39 = data2_8[7];
  var val40 = data3_8[0];
  var val41 = data3_8[1];
  var val42 = data3_8[2];
  var val43 = data3_8[3];
  var val44 = data3_8[4];
  var val45 = data3_8[5];
  var val46 = data3_8[6];
  var val47 = data3_8[7];
  var lidx0 = i32(lindex.x); /* 4 */
  var cast0 = bitcast<u32>(lidx0);
  var cast1 = bitcast<i32>((cast0<<5u));
  var val48 = data4_128[cast1];
  var val49 = data4_128[(cast1+1)];
  var val50 = data4_128[(cast1+10)];
  var val51 = data4_128[(cast1+11)];
  var val52 = data4_128[(cast1+12)];
  var val53 = data4_128[(cast1+13)];
  var val54 = data4_128[(cast1+14)];
  var val55 = data4_128[(cast1+15)];
  var val56 = data4_128[(cast1+16)];
  var val57 = data4_128[(cast1+17)];
  var val58 = data4_128[(cast1+18)];
  var val59 = data4_128[(cast1+19)];
  var val60 = data4_128[(cast1+2)];
  var val61 = data4_128[(cast1+20)];
  var val62 = data4_128[(cast1+21)];
  var val63 = data4_128[(cast1+22)];
  var val64 = data4_128[(cast1+23)];
  var val65 = data4_128[(cast1+24)];
  var val66 = data4_128[(cast1+25)];
  var val67 = data4_128[(cast1+26)];
  var val68 = data4_128[(cast1+27)];
  var val69 = data4_128[(cast1+28)];
  var val70 = data4_128[(cast1+29)];
  var val71 = data4_128[(cast1+3)];
  var val72 = data4_128[(cast1+30)];
  var val73 = data4_128[(cast1+31)];
  var val74 = data4_128[(cast1+4)];
  var val75 = data4_128[(cast1+5)];
  var val76 = data4_128[(cast1+6)];
  var val77 = data4_128[(cast1+7)];
  var val78 = data4_128[(cast1+8)];
  var val79 = data4_128[(cast1+9)];
  var alu1 = (alu0+bitcast<i32>((cast0<<20u)));
  var alu2 = (1/val40);
  var alu3 = (1/val41);
  var alu4 = (1/val42);
  var alu5 = (1/val43);
  var alu6 = (1/val44);
  var alu7 = (1/val45);
  var alu8 = (1/val46);
  var alu9 = (1/val47);
  var alu10 = ((val0-val32)*alu2);
  var alu11 = ((val19-val33)*alu3);
  var alu12 = select(0.0f,alu10,(0.0f<alu10));
  var alu13 = select(0.0f,alu11,(0.0f<alu11));
  var alu14 = ((val24-val34)*alu4);
  var alu15 = select(0.0f,alu14,(0.0f<alu14));
  var alu16 = ((val28-val35)*alu5);
  var alu17 = select(0.0f,alu16,(0.0f<alu16));
  var alu18 = ((val2-val36)*alu6);
  var alu19 = select(0.0f,alu18,(0.0f<alu18));
  var alu20 = ((val6-val37)*alu7);
  var alu21 = select(0.0f,alu20,(0.0f<alu20));
  var alu22 = ((val10-val38)*alu8);
  var alu23 = select(0.0f,alu22,(0.0f<alu22));
  var alu24 = ((val14-val39)*alu9);
  var alu25 = select(0.0f,alu24,(0.0f<alu24));
  var alu26 = ((val1-val32)*alu2);
  var alu27 = ((val20-val33)*alu3);
  var alu28 = select(0.0f,alu26,(0.0f<alu26));
  var alu29 = select(0.0f,alu27,(0.0f<alu27));
  var alu30 = ((val25-val34)*alu4);
  var alu31 = select(0.0f,alu30,(0.0f<alu30));
  var alu32 = ((val29-val35)*alu5);
  var alu33 = select(0.0f,alu32,(0.0f<alu32));
  var alu34 = ((val3-val36)*alu6);
  var alu35 = select(0.0f,alu34,(0.0f<alu34));
  var alu36 = ((val7-val37)*alu7);
  var alu37 = select(0.0f,alu36,(0.0f<alu36));
  var alu38 = ((val11-val38)*alu8);
  var alu39 = select(0.0f,alu38,(0.0f<alu38));
  var alu40 = ((val15-val39)*alu9);
  var alu41 = select(0.0f,alu40,(0.0f<alu40));
  var alu42 = ((val18-val32)*alu2);
  var alu43 = ((val21-val33)*alu3);
  var alu44 = select(0.0f,alu42,(0.0f<alu42));
  var alu45 = select(0.0f,alu43,(0.0f<alu43));
  var alu46 = ((val26-val34)*alu4);
  var alu47 = select(0.0f,alu46,(0.0f<alu46));
  var alu48 = ((val30-val35)*alu5);
  var alu49 = select(0.0f,alu48,(0.0f<alu48));
  var alu50 = ((val4-val36)*alu6);
  var alu51 = select(0.0f,alu50,(0.0f<alu50));
  var alu52 = ((val8-val37)*alu7);
  var alu53 = select(0.0f,alu52,(0.0f<alu52));
  var alu54 = ((val12-val38)*alu8);
  var alu55 = select(0.0f,alu54,(0.0f<alu54));
  var alu56 = ((val16-val39)*alu9);
  var alu57 = select(0.0f,alu56,(0.0f<alu56));
  var alu58 = ((val22-val33)*alu3);
  var alu59 = ((val23-val32)*alu2);
  var alu60 = select(0.0f,alu58,(0.0f<alu58));
  var alu61 = select(0.0f,alu59,(0.0f<alu59));
  var alu62 = ((val27-val34)*alu4);
  var alu63 = select(0.0f,alu62,(0.0f<alu62));
  var alu64 = ((val31-val35)*alu5);
  var alu65 = select(0.0f,alu64,(0.0f<alu64));
  var alu66 = ((val5-val36)*alu6);
  var alu67 = select(0.0f,alu66,(0.0f<alu66));
  var alu68 = ((val9-val37)*alu7);
  var alu69 = select(0.0f,alu68,(0.0f<alu68));
  var alu70 = ((val13-val38)*alu8);
  var alu71 = select(0.0f,alu70,(0.0f<alu70));
  var alu72 = ((val17-val39)*alu9);
  var alu73 = select(0.0f,alu72,(0.0f<alu72));
  data0_4194304[alu1] = ((alu12*val48)+(alu13*val49)+(alu15*val60)+(alu17*val71)+(alu19*val74)+(alu21*val75)+(alu23*val76)+(alu25*val77));
  data0_4194304[(alu1+1)] = ((alu28*val48)+(alu29*val49)+(alu31*val60)+(alu33*val71)+(alu35*val74)+(alu37*val75)+(alu39*val76)+(alu41*val77));
  data0_4194304[(alu1+2)] = ((alu44*val48)+(alu45*val49)+(alu47*val60)+(alu49*val71)+(alu51*val74)+(alu53*val75)+(alu55*val76)+(alu57*val77));
  data0_4194304[(alu1+262144)] = ((alu12*val78)+(alu13*val79)+(alu15*val50)+(alu17*val51)+(alu19*val52)+(alu21*val53)+(alu23*val54)+(alu25*val55));
  data0_4194304[(alu1+262145)] = ((alu28*val78)+(alu29*val79)+(alu31*val50)+(alu33*val51)+(alu35*val52)+(alu37*val53)+(alu39*val54)+(alu41*val55));
  data0_4194304[(alu1+262146)] = ((alu44*val78)+(alu45*val79)+(alu47*val50)+(alu49*val51)+(alu51*val52)+(alu53*val53)+(alu55*val54)+(alu57*val55));
  data0_4194304[(alu1+262147)] = ((alu61*val78)+(alu60*val79)+(alu63*val50)+(alu65*val51)+(alu67*val52)+(alu69*val53)+(alu71*val54)+(alu73*val55));
  data0_4194304[(alu1+3)] = ((alu61*val48)+(alu60*val49)+(alu63*val60)+(alu65*val71)+(alu67*val74)+(alu69*val75)+(alu71*val76)+(alu73*val77));
  data0_4194304[(alu1+524288)] = ((alu12*val56)+(alu13*val57)+(alu15*val58)+(alu17*val59)+(alu19*val61)+(alu21*val62)+(alu23*val63)+(alu25*val64));
  data0_4194304[(alu1+524289)] = ((alu28*val56)+(alu29*val57)+(alu31*val58)+(alu33*val59)+(alu35*val61)+(alu37*val62)+(alu39*val63)+(alu41*val64));
  data0_4194304[(alu1+524290)] = ((alu44*val56)+(alu45*val57)+(alu47*val58)+(alu49*val59)+(alu51*val61)+(alu53*val62)+(alu55*val63)+(alu57*val64));
  data0_4194304[(alu1+524291)] = ((alu61*val56)+(alu60*val57)+(alu63*val58)+(alu65*val59)+(alu67*val61)+(alu69*val62)+(alu71*val63)+(alu73*val64));
  data0_4194304[(alu1+786432)] = ((alu12*val65)+(alu13*val66)+(alu15*val67)+(alu17*val68)+(alu19*val69)+(alu21*val70)+(alu23*val72)+(alu25*val73));
  data0_4194304[(alu1+786433)] = ((alu28*val65)+(alu29*val66)+(alu31*val67)+(alu33*val68)+(alu35*val69)+(alu37*val70)+(alu39*val72)+(alu41*val73));
  data0_4194304[(alu1+786434)] = ((alu44*val65)+(alu45*val66)+(alu47*val67)+(alu49*val68)+(alu51*val69)+(alu53*val70)+(alu55*val72)+(alu57*val73));
  data0_4194304[(alu1+786435)] = ((alu61*val65)+(alu60*val66)+(alu63*val67)+(alu65*val68)+(alu67*val69)+(alu69*val70)+(alu71*val72)+(alu73*val73));
}`;

const E_2_4096_8_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_4194304:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var gidx1 = i32(gindex.y); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast0<<21u))+bitcast<i32>((bitcast<u32>(lidx0)<<18u))));
  var val0 = data1_4194304[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_4194304[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_4194304[alu2];
  var alu3 = (alu0+3);
  var val3 = data1_4194304[alu3];
  var alu4 = (bitcast<i32>((cast0<<3u))+lidx0);
  var val4 = data2_16[alu4];
  var val5 = data3_16[alu4];
  var val6 = data4_4194304[alu0];
  var val7 = data4_4194304[alu1];
  var val8 = data4_4194304[alu2];
  var val9 = data4_4194304[alu3];
  var alu5 = (1/val5);
  var alu6 = ((val0-val4)*alu5);
  var alu7 = select(0.0f,alu6,(0.0f<alu6));
  var alu8 = ((val1-val4)*alu5);
  var alu9 = select(0.0f,alu8,(0.0f<alu8));
  var alu10 = ((val2-val4)*alu5);
  var alu11 = select(0.0f,alu10,(0.0f<alu10));
  var alu12 = ((val3-val4)*alu5);
  var alu13 = select(0.0f,alu12,(0.0f<alu12));
  data0_4194304[alu0] = (alu7+val6);
  data0_4194304[alu1] = (alu9+val7);
  data0_4194304[alu2] = (alu11+val8);
  data0_4194304[alu3] = (alu13+val9);
}`;

const r_2048_32_4_4_16 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_64:array<f32>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 2048 */
  var lidx0 = i32(lindex.x); /* 32 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<7u))+bitcast<i32>((bitcast<u32>(lidx0)<<2u)));
  var val0 = data1_4194304[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_4194304[alu1];
  var val2 = data1_4194304[(alu0+1048576)];
  var val3 = data1_4194304[(alu0+1048577)];
  var val4 = data1_4194304[(alu0+1048578)];
  var val5 = data1_4194304[(alu0+1048579)];
  var val6 = data1_4194304[(alu0+1310720)];
  var val7 = data1_4194304[(alu0+1310721)];
  var val8 = data1_4194304[(alu0+1310722)];
  var val9 = data1_4194304[(alu0+1310723)];
  var val10 = data1_4194304[(alu0+1572864)];
  var val11 = data1_4194304[(alu0+1572865)];
  var val12 = data1_4194304[(alu0+1572866)];
  var val13 = data1_4194304[(alu0+1572867)];
  var val14 = data1_4194304[(alu0+1835008)];
  var val15 = data1_4194304[(alu0+1835009)];
  var val16 = data1_4194304[(alu0+1835010)];
  var val17 = data1_4194304[(alu0+1835011)];
  var alu2 = (alu0+2);
  var val18 = data1_4194304[alu2];
  var val19 = data1_4194304[(alu0+2097152)];
  var val20 = data1_4194304[(alu0+2097153)];
  var val21 = data1_4194304[(alu0+2097154)];
  var val22 = data1_4194304[(alu0+2097155)];
  var val23 = data1_4194304[(alu0+2359296)];
  var val24 = data1_4194304[(alu0+2359297)];
  var val25 = data1_4194304[(alu0+2359298)];
  var val26 = data1_4194304[(alu0+2359299)];
  var alu3 = (alu0+262144);
  var val27 = data1_4194304[alu3];
  var val28 = data1_4194304[(alu0+2621440)];
  var val29 = data1_4194304[(alu0+2621441)];
  var val30 = data1_4194304[(alu0+2621442)];
  var val31 = data1_4194304[(alu0+2621443)];
  var alu4 = (alu0+262145);
  var val32 = data1_4194304[alu4];
  var alu5 = (alu0+262146);
  var val33 = data1_4194304[alu5];
  var alu6 = (alu0+262147);
  var val34 = data1_4194304[alu6];
  var val35 = data1_4194304[(alu0+2883584)];
  var val36 = data1_4194304[(alu0+2883585)];
  var val37 = data1_4194304[(alu0+2883586)];
  var val38 = data1_4194304[(alu0+2883587)];
  var alu7 = (alu0+3);
  var val39 = data1_4194304[alu7];
  var val40 = data1_4194304[(alu0+3145728)];
  var val41 = data1_4194304[(alu0+3145729)];
  var val42 = data1_4194304[(alu0+3145730)];
  var val43 = data1_4194304[(alu0+3145731)];
  var val44 = data1_4194304[(alu0+3407872)];
  var val45 = data1_4194304[(alu0+3407873)];
  var val46 = data1_4194304[(alu0+3407874)];
  var val47 = data1_4194304[(alu0+3407875)];
  var val48 = data1_4194304[(alu0+3670016)];
  var val49 = data1_4194304[(alu0+3670017)];
  var val50 = data1_4194304[(alu0+3670018)];
  var val51 = data1_4194304[(alu0+3670019)];
  var val52 = data1_4194304[(alu0+3932160)];
  var val53 = data1_4194304[(alu0+3932161)];
  var val54 = data1_4194304[(alu0+3932162)];
  var val55 = data1_4194304[(alu0+3932163)];
  var alu8 = (alu0+524288);
  var val56 = data1_4194304[alu8];
  var alu9 = (alu0+524289);
  var val57 = data1_4194304[alu9];
  var alu10 = (alu0+524290);
  var val58 = data1_4194304[alu10];
  var alu11 = (alu0+524291);
  var val59 = data1_4194304[alu11];
  var alu12 = (alu0+786432);
  var val60 = data1_4194304[alu12];
  var alu13 = (alu0+786433);
  var val61 = data1_4194304[alu13];
  var alu14 = (alu0+786434);
  var val62 = data1_4194304[alu14];
  var alu15 = (alu0+786435);
  var val63 = data1_4194304[alu15];
  var val64 = data2_64[0];
  var val65 = data2_64[1];
  var val66 = data2_64[10];
  var val67 = data2_64[11];
  var val68 = data2_64[12];
  var val69 = data2_64[13];
  var val70 = data2_64[14];
  var val71 = data2_64[15];
  var val72 = data2_64[16];
  var val73 = data2_64[17];
  var val74 = data2_64[18];
  var val75 = data2_64[19];
  var val76 = data2_64[2];
  var val77 = data2_64[20];
  var val78 = data2_64[21];
  var val79 = data2_64[22];
  var val80 = data2_64[23];
  var val81 = data2_64[24];
  var val82 = data2_64[25];
  var val83 = data2_64[26];
  var val84 = data2_64[27];
  var val85 = data2_64[28];
  var val86 = data2_64[29];
  var val87 = data2_64[3];
  var val88 = data2_64[30];
  var val89 = data2_64[31];
  var val90 = data2_64[32];
  var val91 = data2_64[33];
  var val92 = data2_64[34];
  var val93 = data2_64[35];
  var val94 = data2_64[36];
  var val95 = data2_64[37];
  var val96 = data2_64[38];
  var val97 = data2_64[39];
  var val98 = data2_64[4];
  var val99 = data2_64[40];
  var val100 = data2_64[41];
  var val101 = data2_64[42];
  var val102 = data2_64[43];
  var val103 = data2_64[44];
  var val104 = data2_64[45];
  var val105 = data2_64[46];
  var val106 = data2_64[47];
  var val107 = data2_64[48];
  var val108 = data2_64[49];
  var val109 = data2_64[5];
  var val110 = data2_64[50];
  var val111 = data2_64[51];
  var val112 = data2_64[52];
  var val113 = data2_64[53];
  var val114 = data2_64[54];
  var val115 = data2_64[55];
  var val116 = data2_64[56];
  var val117 = data2_64[57];
  var val118 = data2_64[58];
  var val119 = data2_64[59];
  var val120 = data2_64[6];
  var val121 = data2_64[60];
  var val122 = data2_64[61];
  var val123 = data2_64[62];
  var val124 = data2_64[63];
  var val125 = data2_64[7];
  var val126 = data2_64[8];
  var val127 = data2_64[9];
  data0_1048576[alu0] = ((val0*val64)+(val27*val65)+(val56*val76)+(val60*val87)+(val2*val98)+(val6*val109)+(val10*val120)+(val14*val125)+(val19*val126)+(val23*val127)+(val28*val66)+(val35*val67)+(val40*val68)+(val44*val69)+(val48*val70)+(val52*val71));
  data0_1048576[alu1] = ((val1*val64)+(val32*val65)+(val57*val76)+(val61*val87)+(val3*val98)+(val7*val109)+(val11*val120)+(val15*val125)+(val20*val126)+(val24*val127)+(val29*val66)+(val36*val67)+(val41*val68)+(val45*val69)+(val49*val70)+(val53*val71));
  data0_1048576[alu2] = ((val18*val64)+(val33*val65)+(val58*val76)+(val62*val87)+(val4*val98)+(val8*val109)+(val12*val120)+(val16*val125)+(val21*val126)+(val25*val127)+(val30*val66)+(val37*val67)+(val42*val68)+(val46*val69)+(val50*val70)+(val54*val71));
  data0_1048576[alu3] = ((val0*val72)+(val27*val73)+(val56*val74)+(val60*val75)+(val2*val77)+(val6*val78)+(val10*val79)+(val14*val80)+(val19*val81)+(val23*val82)+(val28*val83)+(val35*val84)+(val40*val85)+(val44*val86)+(val48*val88)+(val52*val89));
  data0_1048576[alu4] = ((val1*val72)+(val32*val73)+(val57*val74)+(val61*val75)+(val3*val77)+(val7*val78)+(val11*val79)+(val15*val80)+(val20*val81)+(val24*val82)+(val29*val83)+(val36*val84)+(val41*val85)+(val45*val86)+(val49*val88)+(val53*val89));
  data0_1048576[alu5] = ((val18*val72)+(val33*val73)+(val58*val74)+(val62*val75)+(val4*val77)+(val8*val78)+(val12*val79)+(val16*val80)+(val21*val81)+(val25*val82)+(val30*val83)+(val37*val84)+(val42*val85)+(val46*val86)+(val50*val88)+(val54*val89));
  data0_1048576[alu6] = ((val39*val72)+(val34*val73)+(val59*val74)+(val63*val75)+(val5*val77)+(val9*val78)+(val13*val79)+(val17*val80)+(val22*val81)+(val26*val82)+(val31*val83)+(val38*val84)+(val43*val85)+(val47*val86)+(val51*val88)+(val55*val89));
  data0_1048576[alu7] = ((val39*val64)+(val34*val65)+(val59*val76)+(val63*val87)+(val5*val98)+(val9*val109)+(val13*val120)+(val17*val125)+(val22*val126)+(val26*val127)+(val31*val66)+(val38*val67)+(val43*val68)+(val47*val69)+(val51*val70)+(val55*val71));
  data0_1048576[alu8] = ((val0*val90)+(val27*val91)+(val56*val92)+(val60*val93)+(val2*val94)+(val6*val95)+(val10*val96)+(val14*val97)+(val19*val99)+(val23*val100)+(val28*val101)+(val35*val102)+(val40*val103)+(val44*val104)+(val48*val105)+(val52*val106));
  data0_1048576[alu9] = ((val1*val90)+(val32*val91)+(val57*val92)+(val61*val93)+(val3*val94)+(val7*val95)+(val11*val96)+(val15*val97)+(val20*val99)+(val24*val100)+(val29*val101)+(val36*val102)+(val41*val103)+(val45*val104)+(val49*val105)+(val53*val106));
  data0_1048576[alu10] = ((val18*val90)+(val33*val91)+(val58*val92)+(val62*val93)+(val4*val94)+(val8*val95)+(val12*val96)+(val16*val97)+(val21*val99)+(val25*val100)+(val30*val101)+(val37*val102)+(val42*val103)+(val46*val104)+(val50*val105)+(val54*val106));
  data0_1048576[alu11] = ((val39*val90)+(val34*val91)+(val59*val92)+(val63*val93)+(val5*val94)+(val9*val95)+(val13*val96)+(val17*val97)+(val22*val99)+(val26*val100)+(val31*val101)+(val38*val102)+(val43*val103)+(val47*val104)+(val51*val105)+(val55*val106));
  data0_1048576[alu12] = ((val0*val107)+(val27*val108)+(val56*val110)+(val60*val111)+(val2*val112)+(val6*val113)+(val10*val114)+(val14*val115)+(val19*val116)+(val23*val117)+(val28*val118)+(val35*val119)+(val40*val121)+(val44*val122)+(val48*val123)+(val52*val124));
  data0_1048576[alu13] = ((val1*val107)+(val32*val108)+(val57*val110)+(val61*val111)+(val3*val112)+(val7*val113)+(val11*val114)+(val15*val115)+(val20*val116)+(val24*val117)+(val29*val118)+(val36*val119)+(val41*val121)+(val45*val122)+(val49*val123)+(val53*val124));
  data0_1048576[alu14] = ((val18*val107)+(val33*val108)+(val58*val110)+(val62*val111)+(val4*val112)+(val8*val113)+(val12*val114)+(val16*val115)+(val21*val116)+(val25*val117)+(val30*val118)+(val37*val119)+(val42*val121)+(val46*val122)+(val50*val123)+(val54*val124));
  data0_1048576[alu15] = ((val39*val107)+(val34*val108)+(val59*val110)+(val63*val111)+(val5*val112)+(val9*val113)+(val13*val114)+(val17*val115)+(val22*val116)+(val26*val117)+(val31*val118)+(val38*val119)+(val43*val121)+(val47*val122)+(val51*val123)+(val55*val124));
}`;

const r_256_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_256:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 256 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val0 = data1_1048576[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx103 = 0; Lidx103 < 16; Lidx103++) {
    var val1 = buf2[Lidx103];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_256[gidx0] = buf1[0];
  }
}`;

const r_4_16_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_4:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_256:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 4 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_256[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_4[gidx0] = (buf1[0]*3.814697265625e-06f);
  }
}`;

const r_4_64_16_256 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_256:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_4:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx1 = i32(gindex.y); /* 4 */
  var val0 = data2_4[gidx1];
  var gidx0 = i32(gindex.x); /* 64 */
  var lidx0 = i32(lindex.x); /* 16 */
  var cast0 = bitcast<u32>(gidx1);
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    var val1 = data1_1048576[(bitcast<i32>((bitcast<u32>(lidx0)<<8u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<12u))+bitcast<i32>((cast0<<18u)))];
    var alu1 = (val1-val0);
    buf0[0] = (buf0[0]+(alu1*alu1));
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx104 = 0; Lidx104 < 16; Lidx104++) {
    var val2 = buf2[Lidx104];
    buf1[0] = (buf1[0]+val2);
  }
  if ((lidx0==0)) {
    data0_256[(bitcast<i32>((cast0<<6u))+gidx0)] = buf1[0];
  }
}`;

const r_4_16_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
var<workgroup> buf2: array<f32,16>;
@group(0) @binding(1)var<storage,read_write>data0_4:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_256:array<f32>;
@compute @workgroup_size(16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,1>;
  var buf1: array<f32,1>;
  var gidx0 = i32(gindex.x); /* 4 */
  var lidx0 = i32(lindex.x); /* 16 */
  buf0[0] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data1_256[(bitcast<i32>((bitcast<u32>(lidx0)<<2u))+Lidx0+bitcast<i32>((bitcast<u32>(gidx0)<<6u)))];
    buf0[0] = (buf0[0]+val0);
  }
  buf2[lidx0] = buf0[0];
  workgroupBarrier();
  buf1[0] = 0.0f;
  for (var Lidx102 = 0; Lidx102 < 16; Lidx102++) {
    var val1 = buf2[Lidx102];
    buf1[0] = (buf1[0]+val1);
  }
  if ((lidx0==0)) {
    data0_4[gidx0] = sqrt(((buf1[0]*3.814697265625e-06f)+9.999999747378752e-06f));
  }
}`;

const r_64_8_8_16_4_4_4_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_1048576:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_4:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_4:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_432:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 8 */
  var gidx1 = i32(gindex.y); /* 64 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<i32>((bitcast<u32>(gidx1)<<12u));
  var alu0 = (bitcast<i32>((cast0<<9u))+bitcast<i32>((bitcast<u32>(lidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var alu1 = (lidx1<15);
  var alu2 = (0<lidx1);
  var alu3 = (0<(gidx0+lidx0));
  var alu4 = ((bitcast<i32>((cast0<<3u))+lidx0)<63);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    var val0 = data2_4[Lidx0];
    var val1 = data3_4[Lidx0];
    var alu21 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu22 = (alu0+(cast1+bitcast<i32>((bitcast<u32>(Lidx1)<<12u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<18u)));
      var alu23 = (gidx1+Lidx1);
      var alu24 = ((0<alu23)&(alu23<65));
      var val2 = select(0.0f, data1_1048576[(alu22+i32(-4028))], (alu1&alu4&alu24));
      var alu25 = (alu4&alu24);
      var val3 = select(0.0f, data1_1048576[(alu22+i32(-4029))], alu25);
      var val4 = select(0.0f, data1_1048576[(alu22+i32(-4030))], alu25);
      var val5 = select(0.0f, data1_1048576[(alu22+i32(-4031))], alu25);
      var val6 = select(0.0f, data1_1048576[(alu22+i32(-4032))], alu25);
      var val7 = select(0.0f, data1_1048576[(alu22+i32(-4033))], (alu2&alu4&alu24));
      var val8 = select(0.0f, data1_1048576[(alu22+i32(-4092))], (alu1&alu24));
      var val9 = select(0.0f, data1_1048576[(alu22+i32(-4093))], alu24);
      var val10 = select(0.0f, data1_1048576[(alu22+i32(-4094))], alu24);
      var val11 = select(0.0f, data1_1048576[(alu22+i32(-4095))], alu24);
      var val12 = select(0.0f, data1_1048576[(alu22+i32(-4096))], alu24);
      var val13 = select(0.0f, data1_1048576[(alu22+i32(-4097))], (alu2&alu24));
      var val14 = select(0.0f, data1_1048576[(alu22+i32(-4156))], (alu1&alu3&alu24));
      var alu26 = (alu3&alu24);
      var val15 = select(0.0f, data1_1048576[(alu22+i32(-4157))], alu26);
      var val16 = select(0.0f, data1_1048576[(alu22+i32(-4158))], alu26);
      var val17 = select(0.0f, data1_1048576[(alu22+i32(-4159))], alu26);
      var val18 = select(0.0f, data1_1048576[(alu22+i32(-4160))], alu26);
      var val19 = select(0.0f, data1_1048576[(alu22+i32(-4161))], (alu2&alu3&alu24));
      var alu27 = ((Lidx0*108)+(Lidx1*i32(-9)));
      var val20 = data4_432[(alu27+100)];
      var val21 = data4_432[(alu27+101)];
      var val22 = data4_432[(alu27+102)];
      var val23 = data4_432[(alu27+103)];
      var val24 = data4_432[(alu27+104)];
      var val25 = data4_432[(alu27+105)];
      var val26 = data4_432[(alu27+106)];
      var val27 = data4_432[(alu27+107)];
      var val28 = data4_432[(alu27+18)];
      var val29 = data4_432[(alu27+19)];
      var val30 = data4_432[(alu27+20)];
      var val31 = data4_432[(alu27+21)];
      var val32 = data4_432[(alu27+22)];
      var val33 = data4_432[(alu27+23)];
      var val34 = data4_432[(alu27+24)];
      var val35 = data4_432[(alu27+25)];
      var val36 = data4_432[(alu27+26)];
      var val37 = data4_432[(alu27+45)];
      var val38 = data4_432[(alu27+46)];
      var val39 = data4_432[(alu27+47)];
      var val40 = data4_432[(alu27+48)];
      var val41 = data4_432[(alu27+49)];
      var val42 = data4_432[(alu27+50)];
      var val43 = data4_432[(alu27+51)];
      var val44 = data4_432[(alu27+52)];
      var val45 = data4_432[(alu27+53)];
      var val46 = data4_432[(alu27+72)];
      var val47 = data4_432[(alu27+73)];
      var val48 = data4_432[(alu27+74)];
      var val49 = data4_432[(alu27+75)];
      var val50 = data4_432[(alu27+76)];
      var val51 = data4_432[(alu27+77)];
      var val52 = data4_432[(alu27+78)];
      var val53 = data4_432[(alu27+79)];
      var val54 = data4_432[(alu27+80)];
      var val55 = data4_432[(alu27+99)];
      var alu28 = ((val18-val0)*alu21);
      var alu29 = ((val19-val0)*alu21);
      var alu30 = (alu24&alu3);
      var alu31 = select(0.0f,alu28,(0.0f<alu28));
      var alu32 = select(0.0f,alu31,alu30);
      var alu33 = select(0.0f,alu29,(0.0f<alu29));
      var alu34 = select(0.0f,alu33,(alu30&alu2));
      var alu35 = ((val17-val0)*alu21);
      var alu36 = select(0.0f,alu35,(0.0f<alu35));
      var alu37 = select(0.0f,alu36,alu30);
      var alu38 = ((val13-val0)*alu21);
      var alu39 = select(0.0f,alu38,(0.0f<alu38));
      var alu40 = select(0.0f,alu39,(alu24&alu2));
      var alu41 = ((val12-val0)*alu21);
      var alu42 = select(0.0f,alu41,(0.0f<alu41));
      var alu43 = select(0.0f,alu42,alu24);
      var alu44 = ((val11-val0)*alu21);
      var alu45 = select(0.0f,alu44,(0.0f<alu44));
      var alu46 = select(0.0f,alu45,alu24);
      var alu47 = ((val7-val0)*alu21);
      var alu48 = (alu24&alu4);
      var alu49 = select(0.0f,alu47,(0.0f<alu47));
      var alu50 = select(0.0f,alu49,(alu48&alu2));
      var alu51 = ((val6-val0)*alu21);
      var alu52 = select(0.0f,alu51,(0.0f<alu51));
      var alu53 = select(0.0f,alu52,alu48);
      var alu54 = ((val5-val0)*alu21);
      var alu55 = select(0.0f,alu54,(0.0f<alu54));
      var alu56 = select(0.0f,alu55,alu48);
      var alu57 = ((val16-val0)*alu21);
      var alu58 = select(0.0f,alu57,(0.0f<alu57));
      var alu59 = select(0.0f,alu58,alu30);
      var alu60 = ((val15-val0)*alu21);
      var alu61 = select(0.0f,alu60,(0.0f<alu60));
      var alu62 = select(0.0f,alu61,alu30);
      var alu63 = ((val10-val0)*alu21);
      var alu64 = select(0.0f,alu63,(0.0f<alu63));
      var alu65 = select(0.0f,alu64,alu24);
      var alu66 = ((val9-val0)*alu21);
      var alu67 = select(0.0f,alu66,(0.0f<alu66));
      var alu68 = select(0.0f,alu67,alu24);
      var alu69 = ((val4-val0)*alu21);
      var alu70 = select(0.0f,alu69,(0.0f<alu69));
      var alu71 = select(0.0f,alu70,alu48);
      var alu72 = ((val3-val0)*alu21);
      var alu73 = select(0.0f,alu72,(0.0f<alu72));
      var alu74 = select(0.0f,alu73,alu48);
      var alu75 = ((val14-val0)*alu21);
      var alu76 = select(0.0f,alu75,(0.0f<alu75));
      var alu77 = select(0.0f,alu76,(alu30&alu1));
      var alu78 = ((val8-val0)*alu21);
      var alu79 = select(0.0f,alu78,(0.0f<alu78));
      var alu80 = select(0.0f,alu79,(alu24&alu1));
      var alu81 = ((val2-val0)*alu21);
      var alu82 = select(0.0f,alu81,(0.0f<alu81));
      var alu83 = select(0.0f,alu82,(alu48&alu1));
      buf0[0] = (buf0[0]+(alu34*val36)+(alu32*val35)+(alu37*val34)+(alu40*val33)+(alu43*val32)+(alu46*val31)+(alu50*val30)+(alu53*val29)+(alu56*val28));
      buf0[1] = (buf0[1]+(alu34*val45)+(alu32*val44)+(alu37*val43)+(alu40*val42)+(alu43*val41)+(alu46*val40)+(alu50*val39)+(alu53*val38)+(alu56*val37));
      buf0[10] = (buf0[10]+(alu37*val54)+(alu59*val53)+(alu62*val52)+(alu46*val51)+(alu65*val50)+(alu68*val49)+(alu56*val48)+(alu71*val47)+(alu74*val46));
      buf0[11] = (buf0[11]+(alu37*val27)+(alu59*val26)+(alu62*val25)+(alu46*val24)+(alu65*val23)+(alu68*val22)+(alu56*val21)+(alu71*val20)+(alu74*val55));
      buf0[12] = (buf0[12]+(alu59*val36)+(alu62*val35)+(alu77*val34)+(alu65*val33)+(alu68*val32)+(alu80*val31)+(alu71*val30)+(alu74*val29)+(alu83*val28));
      buf0[13] = (buf0[13]+(alu59*val45)+(alu62*val44)+(alu77*val43)+(alu65*val42)+(alu68*val41)+(alu80*val40)+(alu71*val39)+(alu74*val38)+(alu83*val37));
      buf0[14] = (buf0[14]+(alu59*val54)+(alu62*val53)+(alu77*val52)+(alu65*val51)+(alu68*val50)+(alu80*val49)+(alu71*val48)+(alu74*val47)+(alu83*val46));
      buf0[15] = (buf0[15]+(alu59*val27)+(alu62*val26)+(alu77*val25)+(alu65*val24)+(alu68*val23)+(alu80*val22)+(alu71*val21)+(alu74*val20)+(alu83*val55));
      buf0[2] = (buf0[2]+(alu34*val54)+(alu32*val53)+(alu37*val52)+(alu40*val51)+(alu43*val50)+(alu46*val49)+(alu50*val48)+(alu53*val47)+(alu56*val46));
      buf0[3] = (buf0[3]+(alu34*val27)+(alu32*val26)+(alu37*val25)+(alu40*val24)+(alu43*val23)+(alu46*val22)+(alu50*val21)+(alu53*val20)+(alu56*val55));
      buf0[4] = (buf0[4]+(alu32*val36)+(alu37*val35)+(alu59*val34)+(alu43*val33)+(alu46*val32)+(alu65*val31)+(alu53*val30)+(alu56*val29)+(alu71*val28));
      buf0[5] = (buf0[5]+(alu32*val45)+(alu37*val44)+(alu59*val43)+(alu43*val42)+(alu46*val41)+(alu65*val40)+(alu53*val39)+(alu56*val38)+(alu71*val37));
      buf0[6] = (buf0[6]+(alu32*val54)+(alu37*val53)+(alu59*val52)+(alu43*val51)+(alu46*val50)+(alu65*val49)+(alu53*val48)+(alu56*val47)+(alu71*val46));
      buf0[7] = (buf0[7]+(alu32*val27)+(alu37*val26)+(alu59*val25)+(alu43*val24)+(alu46*val23)+(alu65*val22)+(alu53*val21)+(alu56*val20)+(alu71*val55));
      buf0[8] = (buf0[8]+(alu37*val36)+(alu59*val35)+(alu62*val34)+(alu46*val33)+(alu65*val32)+(alu68*val31)+(alu56*val30)+(alu71*val29)+(alu74*val28));
      buf0[9] = (buf0[9]+(alu37*val45)+(alu59*val44)+(alu62*val43)+(alu46*val42)+(alu65*val41)+(alu68*val40)+(alu56*val39)+(alu71*val38)+(alu74*val37));
    }
  }
  var alu102 = (alu0+cast1);
  data0_1048576[alu102] = buf0[0];
  data0_1048576[(alu102+1)] = buf0[4];
  data0_1048576[(alu102+2)] = buf0[8];
  data0_1048576[(alu102+262144)] = buf0[1];
  data0_1048576[(alu102+262145)] = buf0[5];
  data0_1048576[(alu102+262146)] = buf0[9];
  data0_1048576[(alu102+262147)] = buf0[13];
  data0_1048576[(alu102+3)] = buf0[12];
  data0_1048576[(alu102+524288)] = buf0[2];
  data0_1048576[(alu102+524289)] = buf0[6];
  data0_1048576[(alu102+524290)] = buf0[10];
  data0_1048576[(alu102+524291)] = buf0[14];
  data0_1048576[(alu102+786432)] = buf0[3];
  data0_1048576[(alu102+786433)] = buf0[7];
  data0_1048576[(alu102+786434)] = buf0[11];
  data0_1048576[(alu102+786435)] = buf0[15];
}`;

const r_4096_4_16_4_4_4 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_1048576:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_4:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_4:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_64:array<f32>;
@compute @workgroup_size(4,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u)));
  var val0 = data1_1048576[alu0];
  var val1 = data1_1048576[(alu0+1)];
  var val2 = data1_1048576[(alu0+2)];
  var val3 = data1_1048576[(alu0+262144)];
  var val4 = data1_1048576[(alu0+262145)];
  var val5 = data1_1048576[(alu0+262146)];
  var val6 = data1_1048576[(alu0+262147)];
  var val7 = data1_1048576[(alu0+3)];
  var val8 = data1_1048576[(alu0+524288)];
  var val9 = data1_1048576[(alu0+524289)];
  var val10 = data1_1048576[(alu0+524290)];
  var val11 = data1_1048576[(alu0+524291)];
  var val12 = data1_1048576[(alu0+786432)];
  var val13 = data1_1048576[(alu0+786433)];
  var val14 = data1_1048576[(alu0+786434)];
  var val15 = data1_1048576[(alu0+786435)];
  var val16 = data2_4[0];
  var val17 = data2_4[1];
  var val18 = data2_4[2];
  var val19 = data2_4[3];
  var val20 = data3_4[0];
  var val21 = data3_4[1];
  var val22 = data3_4[2];
  var val23 = data3_4[3];
  var lidx0 = i32(lindex.x); /* 4 */
  var cast0 = bitcast<u32>(lidx0);
  var cast1 = bitcast<i32>((cast0<<4u));
  var val24 = data4_64[cast1];
  var val25 = data4_64[(cast1+1)];
  var val26 = data4_64[(cast1+10)];
  var val27 = data4_64[(cast1+11)];
  var val28 = data4_64[(cast1+12)];
  var val29 = data4_64[(cast1+13)];
  var val30 = data4_64[(cast1+14)];
  var val31 = data4_64[(cast1+15)];
  var val32 = data4_64[(cast1+2)];
  var val33 = data4_64[(cast1+3)];
  var val34 = data4_64[(cast1+4)];
  var val35 = data4_64[(cast1+5)];
  var val36 = data4_64[(cast1+6)];
  var val37 = data4_64[(cast1+7)];
  var val38 = data4_64[(cast1+8)];
  var val39 = data4_64[(cast1+9)];
  var alu1 = (alu0+bitcast<i32>((cast0<<20u)));
  var alu2 = (1/val20);
  var alu3 = (1/val21);
  var alu4 = (1/val22);
  var alu5 = (1/val23);
  var alu6 = ((val0-val16)*alu2);
  var alu7 = ((val3-val17)*alu3);
  var alu8 = select(0.0f,alu6,(0.0f<alu6));
  var alu9 = select(0.0f,alu7,(0.0f<alu7));
  var alu10 = ((val8-val18)*alu4);
  var alu11 = select(0.0f,alu10,(0.0f<alu10));
  var alu12 = ((val12-val19)*alu5);
  var alu13 = select(0.0f,alu12,(0.0f<alu12));
  var alu14 = ((val1-val16)*alu2);
  var alu15 = ((val4-val17)*alu3);
  var alu16 = select(0.0f,alu14,(0.0f<alu14));
  var alu17 = select(0.0f,alu15,(0.0f<alu15));
  var alu18 = ((val9-val18)*alu4);
  var alu19 = select(0.0f,alu18,(0.0f<alu18));
  var alu20 = ((val13-val19)*alu5);
  var alu21 = select(0.0f,alu20,(0.0f<alu20));
  var alu22 = ((val2-val16)*alu2);
  var alu23 = ((val5-val17)*alu3);
  var alu24 = select(0.0f,alu22,(0.0f<alu22));
  var alu25 = select(0.0f,alu23,(0.0f<alu23));
  var alu26 = ((val10-val18)*alu4);
  var alu27 = select(0.0f,alu26,(0.0f<alu26));
  var alu28 = ((val14-val19)*alu5);
  var alu29 = select(0.0f,alu28,(0.0f<alu28));
  var alu30 = ((val6-val17)*alu3);
  var alu31 = ((val7-val16)*alu2);
  var alu32 = select(0.0f,alu30,(0.0f<alu30));
  var alu33 = select(0.0f,alu31,(0.0f<alu31));
  var alu34 = ((val11-val18)*alu4);
  var alu35 = select(0.0f,alu34,(0.0f<alu34));
  var alu36 = ((val15-val19)*alu5);
  var alu37 = select(0.0f,alu36,(0.0f<alu36));
  data0_4194304[alu1] = ((alu8*val24)+(alu9*val25)+(alu11*val32)+(alu13*val33));
  data0_4194304[(alu1+1)] = ((alu16*val24)+(alu17*val25)+(alu19*val32)+(alu21*val33));
  data0_4194304[(alu1+2)] = ((alu24*val24)+(alu25*val25)+(alu27*val32)+(alu29*val33));
  data0_4194304[(alu1+262144)] = ((alu8*val34)+(alu9*val35)+(alu11*val36)+(alu13*val37));
  data0_4194304[(alu1+262145)] = ((alu16*val34)+(alu17*val35)+(alu19*val36)+(alu21*val37));
  data0_4194304[(alu1+262146)] = ((alu24*val34)+(alu25*val35)+(alu27*val36)+(alu29*val37));
  data0_4194304[(alu1+262147)] = ((alu33*val34)+(alu32*val35)+(alu35*val36)+(alu37*val37));
  data0_4194304[(alu1+3)] = ((alu33*val24)+(alu32*val25)+(alu35*val32)+(alu37*val33));
  data0_4194304[(alu1+524288)] = ((alu8*val38)+(alu9*val39)+(alu11*val26)+(alu13*val27));
  data0_4194304[(alu1+524289)] = ((alu16*val38)+(alu17*val39)+(alu19*val26)+(alu21*val27));
  data0_4194304[(alu1+524290)] = ((alu24*val38)+(alu25*val39)+(alu27*val26)+(alu29*val27));
  data0_4194304[(alu1+524291)] = ((alu33*val38)+(alu32*val39)+(alu35*val26)+(alu37*val27));
  data0_4194304[(alu1+786432)] = ((alu8*val28)+(alu9*val29)+(alu11*val30)+(alu13*val31));
  data0_4194304[(alu1+786433)] = ((alu16*val28)+(alu17*val29)+(alu19*val30)+(alu21*val31));
  data0_4194304[(alu1+786434)] = ((alu24*val28)+(alu25*val29)+(alu27*val30)+(alu29*val31));
  data0_4194304[(alu1+786435)] = ((alu33*val28)+(alu32*val29)+(alu35*val30)+(alu37*val31));
}`;

const E_4096_8_16_2_4_v1 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_4194304:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_16:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_2097152:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_2097152:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var gidx0 = i32(gindex.x); /* 4096 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var alu0 = (bitcast<i32>((bitcast<u32>(gidx0)<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+bitcast<i32>((bitcast<u32>(lidx0)<<18u)));
  var val0 = data1_4194304[alu0];
  var alu1 = (alu0+1);
  var val1 = data1_4194304[alu1];
  var alu2 = (alu0+2);
  var val2 = data1_4194304[alu2];
  var alu3 = (alu0+2097152);
  var val3 = data1_4194304[alu3];
  var alu4 = (alu0+2097153);
  var val4 = data1_4194304[alu4];
  var alu5 = (alu0+2097154);
  var val5 = data1_4194304[alu5];
  var alu6 = (alu0+2097155);
  var val6 = data1_4194304[alu6];
  var alu7 = (alu0+3);
  var val7 = data1_4194304[alu7];
  var val8 = data2_16[lidx0];
  var alu8 = (lidx0+8);
  var val9 = data2_16[alu8];
  var val10 = data3_16[lidx0];
  var val11 = data3_16[alu8];
  var val12 = data4_2097152[alu0];
  var val13 = data4_2097152[alu1];
  var val14 = data4_2097152[alu2];
  var val15 = data4_2097152[alu7];
  var val16 = data5_2097152[alu0];
  var val17 = data5_2097152[alu1];
  var val18 = data5_2097152[alu2];
  var val19 = data5_2097152[alu7];
  var alu9 = (1/val10);
  var alu10 = (1/val11);
  var alu11 = ((val0-val8)*alu9);
  var alu12 = select(0.0f,alu11,(0.0f<alu11));
  var alu13 = ((val1-val8)*alu9);
  var alu14 = select(0.0f,alu13,(0.0f<alu13));
  var alu15 = ((val2-val8)*alu9);
  var alu16 = select(0.0f,alu15,(0.0f<alu15));
  var alu17 = ((val3-val9)*alu10);
  var alu18 = select(0.0f,alu17,(0.0f<alu17));
  var alu19 = ((val4-val9)*alu10);
  var alu20 = select(0.0f,alu19,(0.0f<alu19));
  var alu21 = ((val5-val9)*alu10);
  var alu22 = select(0.0f,alu21,(0.0f<alu21));
  var alu23 = ((val6-val9)*alu10);
  var alu24 = select(0.0f,alu23,(0.0f<alu23));
  var alu25 = ((val7-val8)*alu9);
  var alu26 = select(0.0f,alu25,(0.0f<alu25));
  data0_4194304[alu0] = (alu12+val12);
  data0_4194304[alu1] = (alu14+val13);
  data0_4194304[alu2] = (alu16+val14);
  data0_4194304[alu3] = (alu18+val16);
  data0_4194304[alu4] = (alu20+val17);
  data0_4194304[alu5] = (alu22+val18);
  data0_4194304[alu6] = (alu24+val19);
  data0_4194304[alu7] = (alu26+val15);
}`;

const r_2_128_16_2_8_16_4_4_16_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_4194304:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_3456:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var gidx1 = i32(gindex.y); /* 128 */
  var gidx2 = i32(gindex.z); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(lidx1);
  var cast1 = bitcast<u32>((gidx0>>4u));
  var alu0 = (lidx0+1);
  var alu1 = (gidx0&15);
  var cast2 = bitcast<u32>(alu1);
  var cast3 = bitcast<i32>((cast2<<8u));
  var alu2 = (bitcast<i32>((cast1<<5u))+bitcast<i32>((cast0<<1u)));
  var alu3 = (bitcast<i32>((cast2<<3u))+lidx0);
  var alu4 = (0<(alu1+lidx0));
  var alu5 = ((bitcast<i32>((cast1<<4u))+lidx1)<31);
  var alu6 = (alu3<126);
  var alu7 = (alu3<127);
  var alu8 = ((lidx0&1)<1);
  var alu9 = ((alu0&1)<1);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    var cast4 = bitcast<i32>((bitcast<u32>(Lidx0)<<18u));
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu26 = (gidx1+Lidx1);
      var alu27 = (alu26+1);
      var cast5 = bitcast<i32>((bitcast<u32>((alu27>>1u))<<12u));
      var alu28 = (alu2+(bitcast<i32>((bitcast<u32>((lidx0>>1u))<<6u))+cast3)+cast5+cast4);
      var alu29 = ((alu27&1)<1);
      var alu30 = ((0<alu26)&(alu26<128));
      var val0 = select(0.0f, data1_4194304[(alu28+i32(-4094))], (alu5&alu7&alu30&alu29&alu8));
      var alu31 = (alu7&alu30&alu29&alu8);
      var val1 = select(0.0f, data1_4194304[(alu28+i32(-4095))], alu31);
      var val2 = select(0.0f, data1_4194304[(alu28+i32(-4096))], alu31);
      var alu32 = (bitcast<i32>((bitcast<u32>((alu0>>1u))<<6u))+cast3+alu2+cast5+cast4);
      var val3 = select(0.0f, data1_4194304[(alu32+i32(-4094))], (alu5&alu6&alu30&alu29&alu9));
      var alu33 = (alu6&alu30&alu29&alu9);
      var val4 = select(0.0f, data1_4194304[(alu32+i32(-4095))], alu33);
      var val5 = select(0.0f, data1_4194304[(alu32+i32(-4096))], alu33);
      var val6 = select(0.0f, data1_4194304[(alu32+i32(-4158))], (alu5&alu4&alu30&alu29&alu9));
      var alu34 = (alu4&alu30&alu29&alu9);
      var val7 = select(0.0f, data1_4194304[(alu32+i32(-4159))], alu34);
      var val8 = select(0.0f, data1_4194304[(alu32+i32(-4160))], alu34);
      var alu35 = ((gidx2*108)+(Lidx1*i32(-9))+(Lidx0*216));
      var val9 = data2_3456[(alu35+100)];
      var val10 = data2_3456[(alu35+101)];
      var val11 = data2_3456[(alu35+102)];
      var val12 = data2_3456[(alu35+103)];
      var val13 = data2_3456[(alu35+104)];
      var val14 = data2_3456[(alu35+105)];
      var val15 = data2_3456[(alu35+106)];
      var val16 = data2_3456[(alu35+107)];
      var val17 = data2_3456[(alu35+18)];
      var val18 = data2_3456[(alu35+19)];
      var val19 = data2_3456[(alu35+20)];
      var val20 = data2_3456[(alu35+21)];
      var val21 = data2_3456[(alu35+22)];
      var val22 = data2_3456[(alu35+23)];
      var val23 = data2_3456[(alu35+24)];
      var val24 = data2_3456[(alu35+25)];
      var val25 = data2_3456[(alu35+26)];
      var val26 = data2_3456[(alu35+45)];
      var val27 = data2_3456[(alu35+46)];
      var val28 = data2_3456[(alu35+47)];
      var val29 = data2_3456[(alu35+48)];
      var val30 = data2_3456[(alu35+49)];
      var val31 = data2_3456[(alu35+50)];
      var val32 = data2_3456[(alu35+51)];
      var val33 = data2_3456[(alu35+52)];
      var val34 = data2_3456[(alu35+53)];
      var val35 = data2_3456[(alu35+72)];
      var val36 = data2_3456[(alu35+73)];
      var val37 = data2_3456[(alu35+74)];
      var val38 = data2_3456[(alu35+75)];
      var val39 = data2_3456[(alu35+76)];
      var val40 = data2_3456[(alu35+77)];
      var val41 = data2_3456[(alu35+78)];
      var val42 = data2_3456[(alu35+79)];
      var val43 = data2_3456[(alu35+80)];
      var val44 = data2_3456[(alu35+99)];
      buf0[0] = (buf0[0]+(val8*val24)+(val2*val21)+(val5*val18));
      buf0[1] = (buf0[1]+(val8*val33)+(val2*val30)+(val5*val27));
      buf0[10] = (buf0[10]+(val7*val42)+(val1*val39)+(val4*val36));
      buf0[11] = (buf0[11]+(val7*val15)+(val1*val12)+(val4*val9));
      buf0[12] = (buf0[12]+(val7*val25)+(val6*val23)+(val1*val22)+(val0*val20)+(val4*val19)+(val3*val17));
      buf0[13] = (buf0[13]+(val7*val34)+(val6*val32)+(val1*val31)+(val0*val29)+(val4*val28)+(val3*val26));
      buf0[14] = (buf0[14]+(val7*val43)+(val6*val41)+(val1*val40)+(val0*val38)+(val4*val37)+(val3*val35));
      buf0[15] = (buf0[15]+(val7*val16)+(val6*val14)+(val1*val13)+(val0*val11)+(val4*val10)+(val3*val44));
      buf0[2] = (buf0[2]+(val8*val42)+(val2*val39)+(val5*val36));
      buf0[3] = (buf0[3]+(val8*val15)+(val2*val12)+(val5*val9));
      buf0[4] = (buf0[4]+(val8*val25)+(val7*val23)+(val2*val22)+(val1*val20)+(val5*val19)+(val4*val17));
      buf0[5] = (buf0[5]+(val8*val34)+(val7*val32)+(val2*val31)+(val1*val29)+(val5*val28)+(val4*val26));
      buf0[6] = (buf0[6]+(val8*val43)+(val7*val41)+(val2*val40)+(val1*val38)+(val5*val37)+(val4*val35));
      buf0[7] = (buf0[7]+(val8*val16)+(val7*val14)+(val2*val13)+(val1*val11)+(val5*val10)+(val4*val44));
      buf0[8] = (buf0[8]+(val7*val24)+(val1*val21)+(val4*val18));
      buf0[9] = (buf0[9]+(val7*val33)+(val1*val30)+(val4*val27));
    }
  }
  var cast6 = bitcast<u32>(gidx2);
  var cast7 = bitcast<i32>((cast6<<2u));
  var val45 = data3_8[cast7];
  var val46 = data3_8[(cast7+1)];
  var val47 = data3_8[(cast7+2)];
  var val48 = data3_8[(cast7+3)];
  var alu54 = (bitcast<i32>((cast1<<6u))+bitcast<i32>((cast0<<2u))+(bitcast<i32>((cast2<<10u))+bitcast<i32>((bitcast<u32>(lidx0)<<7u)))+bitcast<i32>((bitcast<u32>(gidx1)<<14u))+bitcast<i32>((cast6<<23u)));
  data0_16777216[alu54] = (buf0[0]+val45);
  data0_16777216[(alu54+1)] = (buf0[4]+val45);
  data0_16777216[(alu54+2)] = (buf0[8]+val45);
  data0_16777216[(alu54+2097152)] = (buf0[1]+val46);
  data0_16777216[(alu54+2097153)] = (buf0[5]+val46);
  data0_16777216[(alu54+2097154)] = (buf0[9]+val46);
  data0_16777216[(alu54+2097155)] = (buf0[13]+val46);
  data0_16777216[(alu54+3)] = (buf0[12]+val45);
  data0_16777216[(alu54+4194304)] = (buf0[2]+val47);
  data0_16777216[(alu54+4194305)] = (buf0[6]+val47);
  data0_16777216[(alu54+4194306)] = (buf0[10]+val47);
  data0_16777216[(alu54+4194307)] = (buf0[14]+val47);
  data0_16777216[(alu54+6291456)] = (buf0[3]+val48);
  data0_16777216[(alu54+6291457)] = (buf0[7]+val48);
  data0_16777216[(alu54+6291458)] = (buf0[11]+val48);
  data0_16777216[(alu54+6291459)] = (buf0[15]+val48);
}`;

const r_2_128_16_2_8_16_4_4_8_3_3_3 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_16777216:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_8:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_1728:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_8:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,16>;
  var gidx0 = i32(gindex.x); /* 32 */
  var gidx1 = i32(gindex.y); /* 128 */
  var gidx2 = i32(gindex.z); /* 2 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<i32>((bitcast<u32>(gidx1)<<14u));
  var alu0 = (gidx0>>4u);
  var cast1 = bitcast<u32>(alu0);
  var alu1 = (gidx0&15);
  var cast2 = bitcast<u32>(alu1);
  var alu2 = (bitcast<i32>((cast1<<6u))+bitcast<i32>((bitcast<u32>(lidx1)<<2u))+(bitcast<i32>((cast2<<10u))+bitcast<i32>((bitcast<u32>(lidx0)<<7u))));
  var alu3 = (0<(alu0+lidx1));
  var alu4 = (0<(alu1+lidx0));
  var alu5 = ((bitcast<i32>((cast1<<4u))+lidx1)<31);
  var alu6 = ((bitcast<i32>((cast2<<3u))+lidx0)<127);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[10] = 0.0f;
  buf0[11] = 0.0f;
  buf0[12] = 0.0f;
  buf0[13] = 0.0f;
  buf0[14] = 0.0f;
  buf0[15] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  buf0[4] = 0.0f;
  buf0[5] = 0.0f;
  buf0[6] = 0.0f;
  buf0[7] = 0.0f;
  buf0[8] = 0.0f;
  buf0[9] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 8; Lidx0++) {
    var val0 = data2_8[Lidx0];
    var val1 = data3_8[Lidx0];
    var alu23 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 3; Lidx1++) {
      var alu24 = (alu2+(cast0+bitcast<i32>((bitcast<u32>(Lidx1)<<14u)))+bitcast<i32>((bitcast<u32>(Lidx0)<<21u)));
      var alu25 = (gidx1+Lidx1);
      var alu26 = ((0<alu25)&(alu25<129));
      var val2 = select(0.0f, data1_16777216[(alu24+i32(-16252))], (alu5&alu6&alu26));
      var alu27 = (alu6&alu26);
      var val3 = select(0.0f, data1_16777216[(alu24+i32(-16253))], alu27);
      var val4 = select(0.0f, data1_16777216[(alu24+i32(-16254))], alu27);
      var val5 = select(0.0f, data1_16777216[(alu24+i32(-16255))], alu27);
      var val6 = select(0.0f, data1_16777216[(alu24+i32(-16256))], alu27);
      var val7 = select(0.0f, data1_16777216[(alu24+i32(-16257))], (alu3&alu6&alu26));
      var val8 = select(0.0f, data1_16777216[(alu24+i32(-16380))], (alu5&alu26));
      var val9 = select(0.0f, data1_16777216[(alu24+i32(-16381))], alu26);
      var val10 = select(0.0f, data1_16777216[(alu24+i32(-16382))], alu26);
      var val11 = select(0.0f, data1_16777216[(alu24+i32(-16383))], alu26);
      var val12 = select(0.0f, data1_16777216[(alu24+i32(-16384))], alu26);
      var val13 = select(0.0f, data1_16777216[(alu24+i32(-16385))], (alu3&alu26));
      var val14 = select(0.0f, data1_16777216[(alu24+i32(-16508))], (alu5&alu4&alu26));
      var alu28 = (alu4&alu26);
      var val15 = select(0.0f, data1_16777216[(alu24+i32(-16509))], alu28);
      var val16 = select(0.0f, data1_16777216[(alu24+i32(-16510))], alu28);
      var val17 = select(0.0f, data1_16777216[(alu24+i32(-16511))], alu28);
      var val18 = select(0.0f, data1_16777216[(alu24+i32(-16512))], alu28);
      var val19 = select(0.0f, data1_16777216[(alu24+i32(-16513))], (alu3&alu4&alu26));
      var alu29 = ((Lidx0*27)+(Lidx1*9)+(gidx2*864));
      var val20 = data4_1728[(alu29+1)];
      var val21 = data4_1728[(alu29+2)];
      var val22 = data4_1728[(alu29+216)];
      var val23 = data4_1728[(alu29+217)];
      var val24 = data4_1728[(alu29+218)];
      var val25 = data4_1728[(alu29+219)];
      var val26 = data4_1728[(alu29+220)];
      var val27 = data4_1728[(alu29+221)];
      var val28 = data4_1728[(alu29+222)];
      var val29 = data4_1728[(alu29+223)];
      var val30 = data4_1728[(alu29+224)];
      var val31 = data4_1728[(alu29+3)];
      var val32 = data4_1728[(alu29+4)];
      var val33 = data4_1728[(alu29+432)];
      var val34 = data4_1728[(alu29+433)];
      var val35 = data4_1728[(alu29+434)];
      var val36 = data4_1728[(alu29+435)];
      var val37 = data4_1728[(alu29+436)];
      var val38 = data4_1728[(alu29+437)];
      var val39 = data4_1728[(alu29+438)];
      var val40 = data4_1728[(alu29+439)];
      var val41 = data4_1728[(alu29+440)];
      var val42 = data4_1728[(alu29+5)];
      var val43 = data4_1728[(alu29+6)];
      var val44 = data4_1728[(alu29+648)];
      var val45 = data4_1728[(alu29+649)];
      var val46 = data4_1728[(alu29+650)];
      var val47 = data4_1728[(alu29+651)];
      var val48 = data4_1728[(alu29+652)];
      var val49 = data4_1728[(alu29+653)];
      var val50 = data4_1728[(alu29+654)];
      var val51 = data4_1728[(alu29+655)];
      var val52 = data4_1728[(alu29+656)];
      var val53 = data4_1728[(alu29+7)];
      var val54 = data4_1728[(alu29+8)];
      var val55 = data4_1728[alu29];
      var alu30 = ((val18-val0)*alu23);
      var alu31 = ((val19-val0)*alu23);
      var alu32 = (alu26&alu4);
      var alu33 = select(0.0f,alu30,(0.0f<alu30));
      var alu34 = select(0.0f,alu33,alu32);
      var alu35 = select(0.0f,alu31,(0.0f<alu31));
      var alu36 = select(0.0f,alu35,(alu32&alu3));
      var alu37 = ((val17-val0)*alu23);
      var alu38 = select(0.0f,alu37,(0.0f<alu37));
      var alu39 = select(0.0f,alu38,alu32);
      var alu40 = ((val13-val0)*alu23);
      var alu41 = select(0.0f,alu40,(0.0f<alu40));
      var alu42 = select(0.0f,alu41,(alu26&alu3));
      var alu43 = ((val12-val0)*alu23);
      var alu44 = select(0.0f,alu43,(0.0f<alu43));
      var alu45 = select(0.0f,alu44,alu26);
      var alu46 = ((val11-val0)*alu23);
      var alu47 = select(0.0f,alu46,(0.0f<alu46));
      var alu48 = select(0.0f,alu47,alu26);
      var alu49 = ((val7-val0)*alu23);
      var alu50 = (alu26&alu6);
      var alu51 = select(0.0f,alu49,(0.0f<alu49));
      var alu52 = select(0.0f,alu51,(alu50&alu3));
      var alu53 = ((val6-val0)*alu23);
      var alu54 = select(0.0f,alu53,(0.0f<alu53));
      var alu55 = select(0.0f,alu54,alu50);
      var alu56 = ((val5-val0)*alu23);
      var alu57 = select(0.0f,alu56,(0.0f<alu56));
      var alu58 = select(0.0f,alu57,alu50);
      var alu59 = ((val16-val0)*alu23);
      var alu60 = select(0.0f,alu59,(0.0f<alu59));
      var alu61 = select(0.0f,alu60,alu32);
      var alu62 = ((val15-val0)*alu23);
      var alu63 = select(0.0f,alu62,(0.0f<alu62));
      var alu64 = select(0.0f,alu63,alu32);
      var alu65 = ((val10-val0)*alu23);
      var alu66 = select(0.0f,alu65,(0.0f<alu65));
      var alu67 = select(0.0f,alu66,alu26);
      var alu68 = ((val9-val0)*alu23);
      var alu69 = select(0.0f,alu68,(0.0f<alu68));
      var alu70 = select(0.0f,alu69,alu26);
      var alu71 = ((val4-val0)*alu23);
      var alu72 = select(0.0f,alu71,(0.0f<alu71));
      var alu73 = select(0.0f,alu72,alu50);
      var alu74 = ((val3-val0)*alu23);
      var alu75 = select(0.0f,alu74,(0.0f<alu74));
      var alu76 = select(0.0f,alu75,alu50);
      var alu77 = ((val14-val0)*alu23);
      var alu78 = select(0.0f,alu77,(0.0f<alu77));
      var alu79 = select(0.0f,alu78,(alu32&alu5));
      var alu80 = ((val8-val0)*alu23);
      var alu81 = select(0.0f,alu80,(0.0f<alu80));
      var alu82 = select(0.0f,alu81,(alu26&alu5));
      var alu83 = ((val2-val0)*alu23);
      var alu84 = select(0.0f,alu83,(0.0f<alu83));
      var alu85 = select(0.0f,alu84,(alu50&alu5));
      buf0[0] = (buf0[0]+(alu36*val55)+(alu34*val20)+(alu39*val21)+(alu42*val31)+(alu45*val32)+(alu48*val42)+(alu52*val43)+(alu55*val53)+(alu58*val54));
      buf0[1] = (buf0[1]+(alu36*val22)+(alu34*val23)+(alu39*val24)+(alu42*val25)+(alu45*val26)+(alu48*val27)+(alu52*val28)+(alu55*val29)+(alu58*val30));
      buf0[10] = (buf0[10]+(alu39*val33)+(alu61*val34)+(alu64*val35)+(alu48*val36)+(alu67*val37)+(alu70*val38)+(alu58*val39)+(alu73*val40)+(alu76*val41));
      buf0[11] = (buf0[11]+(alu39*val44)+(alu61*val45)+(alu64*val46)+(alu48*val47)+(alu67*val48)+(alu70*val49)+(alu58*val50)+(alu73*val51)+(alu76*val52));
      buf0[12] = (buf0[12]+(alu61*val55)+(alu64*val20)+(alu79*val21)+(alu67*val31)+(alu70*val32)+(alu82*val42)+(alu73*val43)+(alu76*val53)+(alu85*val54));
      buf0[13] = (buf0[13]+(alu61*val22)+(alu64*val23)+(alu79*val24)+(alu67*val25)+(alu70*val26)+(alu82*val27)+(alu73*val28)+(alu76*val29)+(alu85*val30));
      buf0[14] = (buf0[14]+(alu61*val33)+(alu64*val34)+(alu79*val35)+(alu67*val36)+(alu70*val37)+(alu82*val38)+(alu73*val39)+(alu76*val40)+(alu85*val41));
      buf0[15] = (buf0[15]+(alu61*val44)+(alu64*val45)+(alu79*val46)+(alu67*val47)+(alu70*val48)+(alu82*val49)+(alu73*val50)+(alu76*val51)+(alu85*val52));
      buf0[2] = (buf0[2]+(alu36*val33)+(alu34*val34)+(alu39*val35)+(alu42*val36)+(alu45*val37)+(alu48*val38)+(alu52*val39)+(alu55*val40)+(alu58*val41));
      buf0[3] = (buf0[3]+(alu36*val44)+(alu34*val45)+(alu39*val46)+(alu42*val47)+(alu45*val48)+(alu48*val49)+(alu52*val50)+(alu55*val51)+(alu58*val52));
      buf0[4] = (buf0[4]+(alu34*val55)+(alu39*val20)+(alu61*val21)+(alu45*val31)+(alu48*val32)+(alu67*val42)+(alu55*val43)+(alu58*val53)+(alu73*val54));
      buf0[5] = (buf0[5]+(alu34*val22)+(alu39*val23)+(alu61*val24)+(alu45*val25)+(alu48*val26)+(alu67*val27)+(alu55*val28)+(alu58*val29)+(alu73*val30));
      buf0[6] = (buf0[6]+(alu34*val33)+(alu39*val34)+(alu61*val35)+(alu45*val36)+(alu48*val37)+(alu67*val38)+(alu55*val39)+(alu58*val40)+(alu73*val41));
      buf0[7] = (buf0[7]+(alu34*val44)+(alu39*val45)+(alu61*val46)+(alu45*val47)+(alu48*val48)+(alu67*val49)+(alu55*val50)+(alu58*val51)+(alu73*val52));
      buf0[8] = (buf0[8]+(alu39*val55)+(alu61*val20)+(alu64*val21)+(alu48*val31)+(alu67*val32)+(alu70*val42)+(alu58*val43)+(alu73*val53)+(alu76*val54));
      buf0[9] = (buf0[9]+(alu39*val22)+(alu61*val23)+(alu64*val24)+(alu48*val25)+(alu67*val26)+(alu70*val27)+(alu58*val28)+(alu73*val29)+(alu76*val30));
    }
  }
  var cast3 = bitcast<u32>(gidx2);
  var cast4 = bitcast<i32>((cast3<<2u));
  var val56 = data5_8[cast4];
  var val57 = data5_8[(cast4+1)];
  var val58 = data5_8[(cast4+2)];
  var val59 = data5_8[(cast4+3)];
  var alu104 = (alu2+cast0+bitcast<i32>((cast3<<23u)));
  data0_16777216[alu104] = (buf0[0]+val56);
  data0_16777216[(alu104+1)] = (buf0[4]+val56);
  data0_16777216[(alu104+2)] = (buf0[8]+val56);
  data0_16777216[(alu104+2097152)] = (buf0[1]+val57);
  data0_16777216[(alu104+2097153)] = (buf0[5]+val57);
  data0_16777216[(alu104+2097154)] = (buf0[9]+val57);
  data0_16777216[(alu104+2097155)] = (buf0[13]+val57);
  data0_16777216[(alu104+3)] = (buf0[12]+val56);
  data0_16777216[(alu104+4194304)] = (buf0[2]+val58);
  data0_16777216[(alu104+4194305)] = (buf0[6]+val58);
  data0_16777216[(alu104+4194306)] = (buf0[10]+val58);
  data0_16777216[(alu104+4194307)] = (buf0[14]+val58);
  data0_16777216[(alu104+6291456)] = (buf0[3]+val59);
  data0_16777216[(alu104+6291457)] = (buf0[7]+val59);
  data0_16777216[(alu104+6291458)] = (buf0[11]+val59);
  data0_16777216[(alu104+6291459)] = (buf0[15]+val59);
}`;

const r_256_32_4_8_16_4_8_2_2_2 = `fn nan() -> f32 { let bits = 0xffffffffu; return bitcast<f32>(bits); }
@group(0) @binding(0)
var<uniform> INFINITY : f32;
@group(0) @binding(1)var<storage,read_write>data0_16777216:array<f32>;
@group(0) @binding(2)var<storage,read_write>data1_3:array<f32>;
@group(0) @binding(3)var<storage,read_write>data2_16777216:array<f32>;
@group(0) @binding(4)var<storage,read_write>data3_8:array<f32>;
@group(0) @binding(5)var<storage,read_write>data4_8:array<f32>;
@group(0) @binding(6)var<storage,read_write>data5_64:array<f32>;
@group(0) @binding(7)var<storage,read_write>data6_1:array<f32>;
@compute @workgroup_size(8,16) fn main(@builtin(workgroup_id) gindex: vec3<u32>,@builtin(local_invocation_id) lindex: vec3<u32>) {
  var buf0: array<f32,4>;
  var gidx0 = i32(gindex.x); /* 4 */
  var gidx1 = i32(gindex.y); /* 32 */
  var gidx2 = i32(gindex.z); /* 256 */
  var lidx0 = i32(lindex.x); /* 8 */
  var lidx1 = i32(lindex.y); /* 16 */
  var cast0 = bitcast<u32>(gidx0);
  var cast1 = bitcast<u32>(gidx1);
  var cast2 = bitcast<i32>((cast1<<9u));
  var cast3 = bitcast<u32>(lidx1);
  var alu0 = (lidx0+1);
  var alu1 = (bitcast<i32>((cast0<<5u))+bitcast<i32>((cast3<<1u)));
  var alu2 = (0<(gidx1+lidx0));
  var alu3 = ((bitcast<i32>((cast1<<3u))+lidx0)<255);
  buf0[0] = 0.0f;
  buf0[1] = 0.0f;
  buf0[2] = 0.0f;
  buf0[3] = 0.0f;
  for (var Lidx0 = 0; Lidx0 < 8; Lidx0++) {
    var val0 = data3_8[Lidx0];
    var val1 = data4_8[Lidx0];
    var cast4 = bitcast<u32>(Lidx0);
    var cast5 = bitcast<i32>((cast4<<21u));
    var alu8 = (1/val1);
    for (var Lidx1 = 0; Lidx1 < 2; Lidx1++) {
      var alu9 = (gidx2+Lidx1);
      var alu10 = (alu9+1);
      var cast6 = bitcast<i32>((bitcast<u32>((alu10>>1u))<<14u));
      var alu11 = (bitcast<i32>((bitcast<u32>((lidx0>>1u))<<7u))+cast2+alu1+cast6+cast5);
      var alu12 = ((0<alu9)&(alu9<256));
      var alu13 = (alu3&alu12);
      var val2 = select(0.0f, data2_16777216[(alu11+i32(-16383))], alu13);
      var val3 = select(0.0f, data2_16777216[(alu11+i32(-16384))], alu13);
      var alu14 = (bitcast<i32>((bitcast<u32>((alu0>>1u))<<7u))+cast2+alu1+cast6+cast5);
      var alu15 = (alu2&alu12);
      var val4 = select(0.0f, data2_16777216[(alu14+i32(-16511))], alu15);
      var val5 = select(0.0f, data2_16777216[(alu14+i32(-16512))], alu15);
      var alu16 = (bitcast<i32>((cast4<<3u))+(Lidx1*i32(-4)));
      var val6 = data5_64[(alu16+4)];
      var val7 = data5_64[(alu16+5)];
      var val8 = data5_64[(alu16+6)];
      var val9 = data5_64[(alu16+7)];
      var alu17 = ((val3-val0)*alu8);
      var alu18 = ((val5-val0)*alu8);
      var alu19 = ((alu10&1)<1);
      var alu20 = (alu12&alu2&alu19&((alu0&1)<1));
      var alu21 = select(0.0f,alu18,(0.0f<alu18));
      var alu22 = select(0.0f,alu21,alu20);
      var alu23 = (alu12&alu3&alu19&((lidx0&1)<1));
      var alu24 = select(0.0f,alu17,(0.0f<alu17));
      var alu25 = select(0.0f,alu24,alu23);
      var alu26 = ((val2-val0)*alu8);
      var alu27 = ((val4-val0)*alu8);
      var alu28 = select(0.0f,alu27,(0.0f<alu27));
      var alu29 = select(0.0f,alu28,alu20);
      var alu30 = select(0.0f,alu26,(0.0f<alu26));
      var alu31 = select(0.0f,alu30,alu23);
      buf0[0] = (buf0[0]+(alu22*val8)+(alu25*val6));
      buf0[1] = (buf0[1]+(alu22*val9)+(alu25*val7));
      buf0[2] = (buf0[2]+(alu29*val8)+(alu31*val6));
      buf0[3] = (buf0[3]+(alu29*val9)+(alu31*val7));
    }
  }
  var val10 = data1_3[2];
  var val11 = data6_1[0];
  var alu38 = (bitcast<i32>((cast0<<6u))+bitcast<i32>((cast3<<2u))+(bitcast<i32>((cast1<<11u))+bitcast<i32>((bitcast<u32>(lidx0)<<8u)))+bitcast<i32>((bitcast<u32>(gidx2)<<16u)));
  data0_16777216[alu38] = (f32((val10<(1/(1.0f+exp2(((buf0[0]+val11)*-1.4426950216293335f)))))));
  data0_16777216[(alu38+1)] = (f32((val10<(1/(1.0f+exp2(((buf0[1]+val11)*-1.4426950216293335f)))))));
  data0_16777216[(alu38+2)] = (f32((val10<(1/(1.0f+exp2(((buf0[2]+val11)*-1.4426950216293335f)))))));
  data0_16777216[(alu38+3)] = (f32((val10<(1/(1.0f+exp2(((buf0[3]+val11)*-1.4426950216293335f)))))));
}`;

const load = async (device, weight) => {
  const infinityBuf = createInfinityUniformBuf(device);
  const layouts = [device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]}),device.createBindGroupLayout({entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },{ binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }]})];
  const input0 = createEmptyBuf(device, 67108864);
    const input1 = createEmptyBuf(device, 12);
    const buf_7 = createWeightBuf(device, 21952, weight('net.weights.init.0.weight'));
    const buf_20 = createWeightBuf(device, 27648, weight('net.weights.down0.block1.double_conv.0.weight'));
    const buf_26 = createWeightBuf(device, 27648, weight('net.weights.down0.block1.double_conv.3.weight'));
    const buf_33 = createWeightBuf(device, 27648, weight('net.weights.down0.block2.double_conv.0.weight'));
    const buf_39 = createWeightBuf(device, 27648, weight('net.weights.down0.block2.double_conv.3.weight'));
    const buf_46 = createWeightBuf(device, 55296, weight('net.weights.down1.block1.double_conv.0.weight'));
    const buf_48 = createWeightBuf(device, 2048, weight('net.weights.down1.block1.downsample.0.weight'));
    const buf_58 = createWeightBuf(device, 110592, weight('net.weights.down1.block1.double_conv.3.weight'));
    const buf_65 = createWeightBuf(device, 110592, weight('net.weights.down1.block2.double_conv.0.weight'));
    const buf_71 = createWeightBuf(device, 110592, weight('net.weights.down1.block2.double_conv.3.weight'));
    const buf_78 = createWeightBuf(device, 221184, weight('net.weights.down2.block1.double_conv.0.weight'));
    const buf_80 = createWeightBuf(device, 8192, weight('net.weights.down2.block1.downsample.0.weight'));
    const buf_86 = createWeightBuf(device, 442368, weight('net.weights.down2.block1.double_conv.3.weight'));
    const buf_91 = createWeightBuf(device, 442368, weight('net.weights.down2.block2.double_conv.0.weight'));
    const buf_95 = createWeightBuf(device, 442368, weight('net.weights.down2.block2.double_conv.3.weight'));
    const buf_100 = createWeightBuf(device, 884736, weight('net.weights.down3.block1.double_conv.0.weight'));
    const buf_102 = createWeightBuf(device, 32768, weight('net.weights.down3.block1.downsample.0.weight'));
    const buf_108 = createWeightBuf(device, 1769472, weight('net.weights.down3.block1.double_conv.3.weight'));
    const buf_113 = createWeightBuf(device, 1769472, weight('net.weights.down3.block2.double_conv.0.weight'));
    const buf_117 = createWeightBuf(device, 1769472, weight('net.weights.down3.block2.double_conv.3.weight'));
    const buf_122 = createWeightBuf(device, 16384, weight('net.weights.up0.conv1.0.weight'));
    const buf_126 = createWeightBuf(device, 110592, weight('net.weights.up0.tp_conv.0.weight'));
    const buf_130 = createWeightBuf(device, 8192, weight('net.weights.up0.conv2.0.weight'));
    const buf_135 = createWeightBuf(device, 4096, weight('net.weights.up1.conv1.0.weight'));
    const buf_139 = createWeightBuf(device, 27648, weight('net.weights.up1.tp_conv.0.weight'));
    const buf_145 = createWeightBuf(device, 2048, weight('net.weights.up1.conv2.0.weight'));
    const buf_152 = createWeightBuf(device, 1024, weight('net.weights.up2.conv1.0.weight'));
    const buf_158 = createWeightBuf(device, 6912, weight('net.weights.up2.tp_conv.0.weight'));
    const buf_164 = createWeightBuf(device, 512, weight('net.weights.up2.conv2.0.weight'));
    const buf_171 = createWeightBuf(device, 256, weight('net.weights.up3.conv1.0.weight'));
    const buf_177 = createWeightBuf(device, 1728, weight('net.weights.up3.tp_conv.0.weight'));
    const buf_183 = createWeightBuf(device, 256, weight('net.weights.up3.conv2.0.weight'));
    const buf_190 = createWeightBuf(device, 13824, weight('net.weights.tp_conv1.0.weight'));
    const buf_191 = createWeightBuf(device, 32, weight('net.weights.tp_conv1.0.bias'));
    const buf_197 = createWeightBuf(device, 6912, weight('net.weights.conv.0.weight'));
    const buf_198 = createWeightBuf(device, 32, weight('net.weights.conv.0.bias'));
    const output0 = createEmptyBuf(device, 67108864);
    const buf_203 = createWeightBuf(device, 256, weight('net.weights.tp_conv2.weight'));
    const buf_204 = createWeightBuf(device, 4, weight('net.weights.tp_conv2.bias'));
    const pbuf_0 = createEmptyBuf(device, 262144);
    const pbuf_1 = createEmptyBuf(device, 1024);
    const pbuf_2 = createEmptyBuf(device, 262144);
    const pbuf_3 = createEmptyBuf(device, 67108864);
    const pbuf_4 = createEmptyBuf(device, 67108864);
    const pbuf_5 = createEmptyBuf(device, 67108864);
    const pbuf_6 = createEmptyBuf(device, 32);
    const pbuf_7 = createEmptyBuf(device, 16777216);
    const pbuf_8 = createEmptyBuf(device, 16777216);
    const pbuf_9 = createEmptyBuf(device, 4096);
    const pbuf_10 = createEmptyBuf(device, 128);
    const pbuf_11 = createEmptyBuf(device, 4194304);
    const pbuf_12 = createEmptyBuf(device, 1048576);
    const pbuf_13 = createEmptyBuf(device, 262144);
  const gpuWriteBuffer0 = device.createBuffer({size:input0.size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE });
    const gpuWriteBuffer1 = device.createBuffer({size:input1.size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE });
    const gpuReadBuffer0 = device.createBuffer({size:output0.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const kernels = [r_512_32_4_64_4, r_256_16_16, r_16_16, r_512_32_4_64_4_v1, r_256_16_16, r_131072_32_4_256_64_4, r_2_128_16_2_8_16_4_4_7_7_7, r_2_128_16_2_8_16_4_4_7_7_7_v1, r_1024_16_1024, r_1024_16_1024, r_8_16_8, r_8_16_8, r_8_128_16_1024, r_8_128_16_1024, r_8_16_8_v1, r_8_16_8_v1, r_8_64_8_8_16_4_3_3_3, r_8_64_8_8_16_4_3_3_3, r_4_64_8_8_16_4_4_2_8_3_3_3, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, r_4_64_8_8_16_4_4_16_3_3_3, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, E_4096_8_16_2_4, r_4_64_8_8_16_4_4_16_3_3_3_v1, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, r_4_64_8_8_16_4_4_16_3_3_3, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, E_2_4096_8_16_4, r_8_32_2_16_8_4_4_16_3_3_3, r_8_32_2_16_8_4_4_16, r_1024_16_64, r_1024_16_64, r_32_16_2, r_32_16_2, r_32_32_16_64, r_32_32_16_64, r_32_16_2_v1, r_32_16_2_v1, r_8_32_2_16_8_4_4_32_3_3_3, r_1024_16_64, r_32_16_2, r_32_32_16_64, r_32_16_2_v1, E_4_512_8_16_4, r_8_32_2_16_8_4_4_32_3_3_3_v1, r_1024_16_64, r_32_16_2, r_32_32_16_64, r_32_16_2_v1, r_8_32_2_16_8_4_4_32_3_3_3, r_1024_16_64, r_32_16_2, r_32_32_16_64, r_32_16_2_v1, E_4_512_8_16_4_v1, r_16_8_2_16_4_4_4_32_3_3_3, r_16_8_2_16_4_4_4_32, r_64_16_256, r_64_16_256, r_64_16_256_v1, r_64_16_256_v1, r_16_8_2_16_4_4_4_64_3_3_3, r_64_16_256, r_64_16_256_v1, E_8_64_8_16_4, r_16_8_2_16_4_4_4_64_3_3_3_v1, r_64_16_256, r_64_16_256_v1, r_16_8_2_16_4_4_4_64_3_3_3, r_64_16_256, r_64_16_256_v1, E_8_64_8_16_4_v1, r_32_8_8_2_4_4_64_3_3_3, r_32_8_8_2_4_4_16_4, r_128_16_32, r_128_16_32, r_128_16_32_v1, r_128_16_32_v1, r_32_8_8_2_4_4_128_3_3_3, r_128_16_32, r_128_16_32_v1, E_16_8_8_16_4, r_32_8_8_2_4_4_128_3_3_3_v1, r_128_16_32, r_128_16_32_v1, r_32_8_8_2_4_4_128_3_3_3, r_128_16_32, r_128_16_32_v1, E_16_8_8_16_4_v1, r_8_8_16_4_4_32_4, r_32_16_32, r_32_16_32_v1, r_8_8_2_16_4_4_4_32_3_3_3, r_32_16_256, r_32_16_256_v1, r_2_64_8_16_4_4_32, r_64_16_256, r_64_16_256_v1, E_8_64_8_16_4_v2, r_64_4_16_4_4_16_4, r_16_16_256, r_16_16_256_v1, r_4_32_2_16_8_4_4_16_3_3_3, r_512_16_64, r_16_16_2, r_16_32_16_64, r_16_16_2_v1, r_512_8_16_4_4_16, r_1024_16_64, r_32_16_2, r_32_32_16_64, r_32_16_2_v1, E_4_512_8_16_4_v2, r_512_2_16_4_4_32, r_256_16_64, r_8_16_2, r_8_32_16_64, r_8_16_2_v1, r_2_64_8_8_16_4_4_8_3_3_3, r_512_16_256, r_8_16_4, r_8_64_16_256, r_8_16_4_v1, r_4096_4_16_4_4_8, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, E_2_4096_8_16_4_v1, r_2048_32_4_4_16, r_256_16_256, r_4_16_4, r_4_64_16_256, r_4_16_4_v1, r_64_8_8_16_4_4_4_3_3_3, r_256_16_256, r_4_16_4, r_4_64_16_256, r_4_16_4_v1, r_4096_4_16_4_4_4, r_1024_16_256, r_16_16_4, r_16_64_16_256, r_16_16_4_v1, E_4096_8_16_2_4_v1, r_2_128_16_2_8_16_4_4_16_3_3_3, r_1024_16_1024, r_8_16_8, r_8_128_16_1024, r_8_16_8_v1, r_2_128_16_2_8_16_4_4_8_3_3_3, r_1024_16_1024, r_8_16_8, r_8_128_16_1024, r_8_16_8_v1, r_256_32_4_8_16_4_8_2_2_2];
  const pipelines = await Promise.all(kernels.map((code, i) => device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layouts[i]] }),
    compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
  })));
  return async (_input0,_input1) => {
    const commandEncoder = device.createCommandEncoder();
    await gpuWriteBuffer0.mapAsync(GPUMapMode.WRITE);
    new Float32Array(gpuWriteBuffer0.getMappedRange()).set(_input0);
    gpuWriteBuffer0.unmap();
    commandEncoder.copyBufferToBuffer(gpuWriteBuffer0, 0, input0, 0, gpuWriteBuffer0.size);
    await gpuWriteBuffer1.mapAsync(GPUMapMode.WRITE);
    new Float32Array(gpuWriteBuffer1.getMappedRange()).set(_input1);
    gpuWriteBuffer1.unmap();
    commandEncoder.copyBufferToBuffer(gpuWriteBuffer1, 0, input1, 0, gpuWriteBuffer1.size);
    addComputePass(device, commandEncoder, pipelines[0], layouts[0], infinityBuf, [pbuf_0, input0, input1], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[1], layouts[1], infinityBuf, [pbuf_1, pbuf_0], [256, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[2], layouts[2], infinityBuf, [pbuf_0, pbuf_1], [1, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[3], layouts[3], infinityBuf, [pbuf_2, input0, input1, pbuf_0], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[4], layouts[4], infinityBuf, [pbuf_0, pbuf_2], [256, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[5], layouts[5], infinityBuf, [pbuf_3, input0, input1, pbuf_1, pbuf_0], [32768, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[6], layouts[6], infinityBuf, [pbuf_4, pbuf_3, buf_7], [32, 128, 2]);
    addComputePass(device, commandEncoder, pipelines[7], layouts[7], infinityBuf, [pbuf_5, pbuf_3, buf_7], [32, 128, 2]);
    addComputePass(device, commandEncoder, pipelines[8], layouts[8], infinityBuf, [pbuf_2, pbuf_4], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[9], layouts[9], infinityBuf, [pbuf_0, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[10], layouts[10], infinityBuf, [pbuf_1, pbuf_2], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[11], layouts[11], infinityBuf, [pbuf_2, pbuf_0], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[12], layouts[12], infinityBuf, [pbuf_0, pbuf_4, pbuf_1], [128, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[13], layouts[13], infinityBuf, [pbuf_3, pbuf_5, pbuf_2], [128, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[14], layouts[14], infinityBuf, [pbuf_6, pbuf_0], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[15], layouts[15], infinityBuf, [pbuf_0, pbuf_3], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[16], layouts[16], infinityBuf, [pbuf_3, pbuf_4, pbuf_1, pbuf_6], [8, 64, 8]);
    addComputePass(device, commandEncoder, pipelines[17], layouts[17], infinityBuf, [pbuf_4, pbuf_5, pbuf_2, pbuf_0], [8, 64, 8]);
    addComputePass(device, commandEncoder, pipelines[18], layouts[18], infinityBuf, [pbuf_5, pbuf_3, pbuf_4, buf_20], [8, 64, 4]);
    addComputePass(device, commandEncoder, pipelines[19], layouts[19], infinityBuf, [pbuf_2, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[20], layouts[20], infinityBuf, [pbuf_1, pbuf_2], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[21], layouts[21], infinityBuf, [pbuf_0, pbuf_5, pbuf_1], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[22], layouts[22], infinityBuf, [pbuf_2, pbuf_0], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[23], layouts[23], infinityBuf, [pbuf_7, pbuf_5, pbuf_1, pbuf_2, buf_26], [8, 64, 4]);
    addComputePass(device, commandEncoder, pipelines[24], layouts[24], infinityBuf, [pbuf_0, pbuf_7], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[25], layouts[25], infinityBuf, [pbuf_1, pbuf_0], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[26], layouts[26], infinityBuf, [pbuf_2, pbuf_7, pbuf_1], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[27], layouts[27], infinityBuf, [pbuf_0, pbuf_2], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[28], layouts[28], infinityBuf, [pbuf_5, pbuf_7, pbuf_1, pbuf_0, pbuf_3, pbuf_4], [4096, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[29], layouts[29], infinityBuf, [pbuf_7, pbuf_5, buf_33], [8, 64, 4]);
    addComputePass(device, commandEncoder, pipelines[30], layouts[30], infinityBuf, [pbuf_2, pbuf_7], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[31], layouts[31], infinityBuf, [pbuf_1, pbuf_2], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[32], layouts[32], infinityBuf, [pbuf_0, pbuf_7, pbuf_1], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[33], layouts[33], infinityBuf, [pbuf_2, pbuf_0], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[34], layouts[34], infinityBuf, [pbuf_8, pbuf_7, pbuf_1, pbuf_2, buf_39], [8, 64, 4]);
    addComputePass(device, commandEncoder, pipelines[35], layouts[35], infinityBuf, [pbuf_0, pbuf_8], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[36], layouts[36], infinityBuf, [pbuf_1, pbuf_0], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[37], layouts[37], infinityBuf, [pbuf_2, pbuf_8, pbuf_1], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[38], layouts[38], infinityBuf, [pbuf_0, pbuf_2], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[39], layouts[39], infinityBuf, [pbuf_7, pbuf_8, pbuf_1, pbuf_0, pbuf_5], [4096, 2, 1]);
    addComputePass(device, commandEncoder, pipelines[40], layouts[40], infinityBuf, [pbuf_8, pbuf_7, buf_46], [2, 32, 8]);
    addComputePass(device, commandEncoder, pipelines[41], layouts[41], infinityBuf, [pbuf_5, pbuf_7, buf_48], [2, 32, 8]);
    addComputePass(device, commandEncoder, pipelines[42], layouts[42], infinityBuf, [pbuf_2, pbuf_8], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[43], layouts[43], infinityBuf, [pbuf_0, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[44], layouts[44], infinityBuf, [pbuf_1, pbuf_2], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[45], layouts[45], infinityBuf, [pbuf_2, pbuf_0], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[46], layouts[46], infinityBuf, [pbuf_0, pbuf_8, pbuf_1], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[47], layouts[47], infinityBuf, [pbuf_9, pbuf_5, pbuf_2], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[48], layouts[48], infinityBuf, [pbuf_10, pbuf_0], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[49], layouts[49], infinityBuf, [pbuf_0, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[50], layouts[50], infinityBuf, [pbuf_11, pbuf_8, pbuf_1, pbuf_10, buf_58], [2, 32, 8]);
    addComputePass(device, commandEncoder, pipelines[51], layouts[51], infinityBuf, [pbuf_9, pbuf_11], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[52], layouts[52], infinityBuf, [pbuf_10, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[53], layouts[53], infinityBuf, [pbuf_9, pbuf_11, pbuf_10], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[54], layouts[54], infinityBuf, [pbuf_1, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[55], layouts[55], infinityBuf, [pbuf_8, pbuf_11, pbuf_10, pbuf_1, pbuf_5, pbuf_2, pbuf_0], [512, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[56], layouts[56], infinityBuf, [pbuf_11, pbuf_8, buf_65], [2, 32, 8]);
    addComputePass(device, commandEncoder, pipelines[57], layouts[57], infinityBuf, [pbuf_9, pbuf_11], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[58], layouts[58], infinityBuf, [pbuf_10, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[59], layouts[59], infinityBuf, [pbuf_9, pbuf_11, pbuf_10], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[60], layouts[60], infinityBuf, [pbuf_1, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[61], layouts[61], infinityBuf, [pbuf_5, pbuf_11, pbuf_10, pbuf_1, buf_71], [2, 32, 8]);
    addComputePass(device, commandEncoder, pipelines[62], layouts[62], infinityBuf, [pbuf_9, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[63], layouts[63], infinityBuf, [pbuf_10, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[64], layouts[64], infinityBuf, [pbuf_9, pbuf_5, pbuf_10], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[65], layouts[65], infinityBuf, [pbuf_1, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[66], layouts[66], infinityBuf, [pbuf_11, pbuf_5, pbuf_10, pbuf_1, pbuf_8], [512, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[67], layouts[67], infinityBuf, [pbuf_8, pbuf_11, buf_78], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[68], layouts[68], infinityBuf, [pbuf_5, pbuf_11, buf_80], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[69], layouts[69], infinityBuf, [pbuf_1, pbuf_8], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[70], layouts[70], infinityBuf, [pbuf_9, pbuf_5], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[71], layouts[71], infinityBuf, [pbuf_2, pbuf_8, pbuf_1], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[72], layouts[72], infinityBuf, [pbuf_0, pbuf_5, pbuf_9], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[73], layouts[73], infinityBuf, [pbuf_12, pbuf_8, pbuf_1, pbuf_2, buf_86], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[74], layouts[74], infinityBuf, [pbuf_1, pbuf_12], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[75], layouts[75], infinityBuf, [pbuf_2, pbuf_12, pbuf_1], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[76], layouts[76], infinityBuf, [pbuf_8, pbuf_12, pbuf_1, pbuf_2, pbuf_5, pbuf_9, pbuf_0], [64, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[77], layouts[77], infinityBuf, [pbuf_12, pbuf_8, buf_91], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[78], layouts[78], infinityBuf, [pbuf_1, pbuf_12], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[79], layouts[79], infinityBuf, [pbuf_9, pbuf_12, pbuf_1], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[80], layouts[80], infinityBuf, [pbuf_5, pbuf_12, pbuf_1, pbuf_9, buf_95], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[81], layouts[81], infinityBuf, [pbuf_1, pbuf_5], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[82], layouts[82], infinityBuf, [pbuf_9, pbuf_5, pbuf_1], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[83], layouts[83], infinityBuf, [pbuf_12, pbuf_5, pbuf_1, pbuf_9, pbuf_8], [64, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[84], layouts[84], infinityBuf, [pbuf_2, pbuf_12, buf_100], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[85], layouts[85], infinityBuf, [pbuf_0, pbuf_12, buf_102], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[86], layouts[86], infinityBuf, [pbuf_1, pbuf_2], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[87], layouts[87], infinityBuf, [pbuf_9, pbuf_0], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[88], layouts[88], infinityBuf, [pbuf_8, pbuf_2, pbuf_1], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[89], layouts[89], infinityBuf, [pbuf_5, pbuf_0, pbuf_9], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[90], layouts[90], infinityBuf, [pbuf_13, pbuf_2, pbuf_1, pbuf_8, buf_108], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[91], layouts[91], infinityBuf, [pbuf_1, pbuf_13], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[92], layouts[92], infinityBuf, [pbuf_2, pbuf_13, pbuf_1], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[93], layouts[93], infinityBuf, [pbuf_8, pbuf_13, pbuf_1, pbuf_2, pbuf_0, pbuf_9, pbuf_5], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[94], layouts[94], infinityBuf, [pbuf_13, pbuf_8, buf_113], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[95], layouts[95], infinityBuf, [pbuf_1, pbuf_13], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[96], layouts[96], infinityBuf, [pbuf_9, pbuf_13, pbuf_1], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[97], layouts[97], infinityBuf, [pbuf_2, pbuf_13, pbuf_1, pbuf_9, buf_117], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[98], layouts[98], infinityBuf, [pbuf_1, pbuf_2], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[99], layouts[99], infinityBuf, [pbuf_9, pbuf_2, pbuf_1], [128, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[100], layouts[100], infinityBuf, [pbuf_0, pbuf_2, pbuf_1, pbuf_9, pbuf_8], [8, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[101], layouts[101], infinityBuf, [pbuf_13, pbuf_0, buf_122], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[102], layouts[102], infinityBuf, [pbuf_10, pbuf_13], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[103], layouts[103], infinityBuf, [pbuf_1, pbuf_13, pbuf_10], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[104], layouts[104], infinityBuf, [pbuf_8, pbuf_13, pbuf_10, pbuf_1, buf_126], [8, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[105], layouts[105], infinityBuf, [pbuf_10, pbuf_8], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[106], layouts[106], infinityBuf, [pbuf_1, pbuf_8, pbuf_10], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[107], layouts[107], infinityBuf, [pbuf_5, pbuf_8, pbuf_10, pbuf_1, buf_130], [64, 2, 1]);
    addComputePass(device, commandEncoder, pipelines[108], layouts[108], infinityBuf, [pbuf_1, pbuf_5], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[109], layouts[109], infinityBuf, [pbuf_9, pbuf_5, pbuf_1], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[110], layouts[110], infinityBuf, [pbuf_8, pbuf_5, pbuf_1, pbuf_9, pbuf_12], [64, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[111], layouts[111], infinityBuf, [pbuf_2, pbuf_8, buf_135], [64, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[112], layouts[112], infinityBuf, [pbuf_10, pbuf_2], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[113], layouts[113], infinityBuf, [pbuf_1, pbuf_2, pbuf_10], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[114], layouts[114], infinityBuf, [pbuf_8, pbuf_2, pbuf_10, pbuf_1, buf_139], [2, 32, 4]);
    addComputePass(device, commandEncoder, pipelines[115], layouts[115], infinityBuf, [pbuf_9, pbuf_8], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[116], layouts[116], infinityBuf, [pbuf_10, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[117], layouts[117], infinityBuf, [pbuf_9, pbuf_8, pbuf_10], [32, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[118], layouts[118], infinityBuf, [pbuf_1, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[119], layouts[119], infinityBuf, [pbuf_5, pbuf_8, pbuf_10, pbuf_1, buf_145], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[120], layouts[120], infinityBuf, [pbuf_9, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[121], layouts[121], infinityBuf, [pbuf_10, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[122], layouts[122], infinityBuf, [pbuf_9, pbuf_5, pbuf_10], [32, 32, 1]);
    addComputePass(device, commandEncoder, pipelines[123], layouts[123], infinityBuf, [pbuf_1, pbuf_9], [32, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[124], layouts[124], infinityBuf, [pbuf_8, pbuf_5, pbuf_10, pbuf_1, pbuf_11], [512, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[125], layouts[125], infinityBuf, [pbuf_12, pbuf_8, buf_152], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[126], layouts[126], infinityBuf, [pbuf_1, pbuf_12], [256, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[127], layouts[127], infinityBuf, [pbuf_6, pbuf_1], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[128], layouts[128], infinityBuf, [pbuf_1, pbuf_12, pbuf_6], [32, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[129], layouts[129], infinityBuf, [pbuf_10, pbuf_1], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[130], layouts[130], infinityBuf, [pbuf_8, pbuf_12, pbuf_6, pbuf_10, buf_158], [8, 64, 2]);
    addComputePass(device, commandEncoder, pipelines[131], layouts[131], infinityBuf, [pbuf_9, pbuf_8], [512, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[132], layouts[132], infinityBuf, [pbuf_6, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[133], layouts[133], infinityBuf, [pbuf_9, pbuf_8, pbuf_6], [64, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[134], layouts[134], infinityBuf, [pbuf_10, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[135], layouts[135], infinityBuf, [pbuf_5, pbuf_8, pbuf_6, pbuf_10, buf_164], [4096, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[136], layouts[136], infinityBuf, [pbuf_9, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[137], layouts[137], infinityBuf, [pbuf_10, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[138], layouts[138], infinityBuf, [pbuf_9, pbuf_5, pbuf_10], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[139], layouts[139], infinityBuf, [pbuf_1, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[140], layouts[140], infinityBuf, [pbuf_8, pbuf_5, pbuf_10, pbuf_1, pbuf_7], [4096, 2, 1]);
    addComputePass(device, commandEncoder, pipelines[141], layouts[141], infinityBuf, [pbuf_11, pbuf_8, buf_171], [2048, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[142], layouts[142], infinityBuf, [pbuf_1, pbuf_11], [256, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[143], layouts[143], infinityBuf, [pbuf_6, pbuf_1], [4, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[144], layouts[144], infinityBuf, [pbuf_1, pbuf_11, pbuf_6], [64, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[145], layouts[145], infinityBuf, [pbuf_10, pbuf_1], [4, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[146], layouts[146], infinityBuf, [pbuf_7, pbuf_11, pbuf_6, pbuf_10, buf_177], [8, 64, 1]);
    addComputePass(device, commandEncoder, pipelines[147], layouts[147], infinityBuf, [pbuf_1, pbuf_7], [256, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[148], layouts[148], infinityBuf, [pbuf_6, pbuf_1], [4, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[149], layouts[149], infinityBuf, [pbuf_1, pbuf_7, pbuf_6], [64, 4, 1]);
    addComputePass(device, commandEncoder, pipelines[150], layouts[150], infinityBuf, [pbuf_10, pbuf_1], [4, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[151], layouts[151], infinityBuf, [pbuf_8, pbuf_7, pbuf_6, pbuf_10, buf_183], [4096, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[152], layouts[152], infinityBuf, [pbuf_9, pbuf_8], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[153], layouts[153], infinityBuf, [pbuf_10, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[154], layouts[154], infinityBuf, [pbuf_9, pbuf_8, pbuf_10], [64, 16, 1]);
    addComputePass(device, commandEncoder, pipelines[155], layouts[155], infinityBuf, [pbuf_1, pbuf_9], [16, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[156], layouts[156], infinityBuf, [pbuf_7, pbuf_8, pbuf_10, pbuf_1, pbuf_3, pbuf_4], [4096, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[157], layouts[157], infinityBuf, [pbuf_5, pbuf_7, buf_190, buf_191], [32, 128, 2]);
    addComputePass(device, commandEncoder, pipelines[158], layouts[158], infinityBuf, [pbuf_9, pbuf_5], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[159], layouts[159], infinityBuf, [pbuf_6, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[160], layouts[160], infinityBuf, [pbuf_9, pbuf_5, pbuf_6], [128, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[161], layouts[161], infinityBuf, [pbuf_10, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[162], layouts[162], infinityBuf, [pbuf_3, pbuf_5, pbuf_6, pbuf_10, buf_197, buf_198], [32, 128, 2]);
    addComputePass(device, commandEncoder, pipelines[163], layouts[163], infinityBuf, [pbuf_9, pbuf_3], [1024, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[164], layouts[164], infinityBuf, [pbuf_6, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[165], layouts[165], infinityBuf, [pbuf_9, pbuf_3, pbuf_6], [128, 8, 1]);
    addComputePass(device, commandEncoder, pipelines[166], layouts[166], infinityBuf, [pbuf_10, pbuf_9], [8, 1, 1]);
    addComputePass(device, commandEncoder, pipelines[167], layouts[167], infinityBuf, [output0, input1, pbuf_3, pbuf_6, pbuf_10, buf_203, buf_204], [4, 32, 256]);
    commandEncoder.copyBufferToBuffer(output0, 0, gpuReadBuffer0, 0, output0.size);
    device.queue.submit([commandEncoder.finish()]);
    await gpuReadBuffer0.mapAsync(GPUMapMode.READ);
    const resultBuffer0 = new Float32Array(gpuReadBuffer0.size/4);
    resultBuffer0.set(new Float32Array(gpuReadBuffer0.getMappedRange()));
    gpuReadBuffer0.unmap();
    return [resultBuffer0];
  };
};
return { load };
})();
export default mask;
