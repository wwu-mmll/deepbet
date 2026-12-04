import {bet} from './pipeline.js';
import {loadNets} from './nets.js';
import {scanDicom} from './formats.js';

if (self.name === 'wasm-thread') {
  onmessage = ({data: {module, mem, tid, nt, stackTop, ctlPtr}}) => {
    WebAssembly.instantiate(module, {env: {memory: mem}}).then(({exports: ex}) => {
      ex.__stack_pointer.value = stackTop;
      const ctl = new Int32Array(mem.buffer, ctlPtr, 4);
      let seen = Atomics.load(ctl, 0);
      postMessage('ready');
      for (;;) {
        Atomics.wait(ctl, 0, seen);
        seen = Atomics.load(ctl, 0);
        ex.run_all(tid, nt);
        Atomics.add(ctl, 1, 1); Atomics.notify(ctl, 1);
      }
    });
  };
} else {
  const netsReady = loadNets('models/').then(({nets, ...info}) => {
    postMessage({ready: true, ...info});
    return nets;
  }).catch(e => {
    postMessage({error: 'Cannot start: ' + e.message});
    return null;
  });

  onmessage = async ({data: {files, opts, scan}}) => {
    try {
      if (scan) return postMessage(await scanDicom(scan));
      const nets = await netsReady;
      if (!nets) throw new Error('The models failed to load');
      const {tiv, brainNii, maskNii} = await bet(files, nets, opts);
      postMessage({tiv, brainNii, maskNii}, [brainNii.buffer, maskNii.buffer]);
    } catch (e) { postMessage({error: String(e.message || e)}); }
  };
}
