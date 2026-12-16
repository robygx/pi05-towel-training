import jax,jax.numpy as j,numpy as np
jax.config.update("jax_transfer_guard_device_to_device","disallow_explicit")
from jax.sharding import NamedSharding,PartitionSpec as S
mesh=jax.make_mesh((1,2),('batch','fsdp'))
r=NamedSharding(mesh,S())
d=NamedSharding(mesh,S(('batch','fsdp')))
with jax.default_device(jax.devices()[0]):
    keys=jax.random.split(jax.random.key(42))
for k in keys:
    data=np.asarray(jax.device_get(jax.random.key_data(k)))
    key=jax.random.wrap_key_data(jax.device_put(data,r))
    assert all(np.array_equal(np.asarray(jax.random.key_data(t.data)),data) for t in key.addressable_shards)
print('KEY_OK',flush=True)
for dtype in (np.float32,j.bfloat16):
    x=np.arange(1024*128,dtype=np.int32).reshape(1024,128)%7
    w=(np.arange(128*64,dtype=np.int32).reshape(128,64)%3)-1
    ref=x@w
    inputs=jax.make_array_from_process_local_data(d,x.astype(dtype))
    model=jax.device_put(w.astype(dtype),d)
    mat=jax.jit(lambda a,b: (a@b,(a@b).astype(j.float32).sum()),in_shardings=(d,d),out_shardings=(d,r))
    for i in range(4):
        out,scalar=mat(inputs,model)
        assert np.array_equal(np.array(out),ref)
        assert all(int(t.data)==ref.sum() for t in scalar.addressable_shards)
    print('FSDP_OK',dtype,flush=True)
try:
    jax.device_put(j.arange(1024),jax.devices()[1]).block_until_ready()
except Exception as e:
    print('GUARD',type(e).__name__,str(e)[:96])
else:raise RuntimeError('Explicit device copy guard inactive')
