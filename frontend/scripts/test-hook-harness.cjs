// Minimal hook lifecycle harness; no DOM or network is created.
exports.hookHarness = function(create) {
  const slots = [];
  let cursor = 0, pending = [], mounted = true;
  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === 'function' ? initial() : initial;
      return [slots[index], value => {
        if (!mounted) throw new Error('State update after unmount');
        slots[index] = typeof value === 'function' ? value(slots[index]) : value;
      }];
    },
    useRef(initial) { const index=cursor++; return slots[index] ??= {current:initial}; },
    useEffect(effect, deps) {
      const index=cursor++, old=slots[index];
      if (!old || !deps || deps.some((value,i) => !Object.is(value,old.deps[i]))) {
        pending.push(() => { old?.cleanup?.(); slots[index]={deps,cleanup:effect()}; });
      }
    },
    useCallback(fn) { return fn; },
  };
  const hook=create(react);
  return {
    render(...args) { cursor=0; pending=[]; const value=hook(...args); pending.forEach(fn=>fn()); return value; },
    unmount() { slots.forEach(slot=>slot?.cleanup?.()); mounted=false; },
  };
};

exports.deferred = function() {
  let resolve,reject;
  const promise=new Promise((yes,no)=>{resolve=yes;reject=no;});
  return {promise,resolve,reject};
};

exports.fakeTimeouts = function() {
  const originalSet=global.setTimeout,originalClear=global.clearTimeout;
  const pending=new Map(); let sequence=0;
  global.setTimeout=fn=>{pending.set(++sequence,fn);return sequence;};
  global.clearTimeout=id=>pending.delete(id);
  return {
    async flush() { const jobs=[...pending.values()]; pending.clear(); jobs.forEach(fn=>fn()); await Promise.resolve(); },
    restore() { global.setTimeout=originalSet; global.clearTimeout=originalClear; },
    get size() { return pending.size; },
  };
};
