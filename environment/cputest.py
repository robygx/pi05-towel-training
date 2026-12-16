import jax,jax.numpy as j,numpy as np
print("devices",jax.devices())
for dtype in [j.int32,j.float32,j.bfloat16]:
    x=np.stack([np.arange(262144,dtype=np.int32)%17+1,np.arange(262144,dtype=np.int32)%23+2])
    y=x.astype(dtype)
    a=jax.pmap(lambda v:jax.lax.psum(v,"g"),axis_name="g")
    b=jax.pmap(lambda v:jax.lax.all_gather(v,"g"),axis_name="g")
    for _ in range(3):
        z=np.array(a(y).block_until_ready())
        t=np.array(b(y).block_until_ready())
        print(dtype,'sum',z[:,0:3].tolist(),'sum_bad',int(np.sum(z!=np.sum(x,axis=0))),'gather_bad',int(np.sum(t!=x)),flush=True)
        assert (z==x.sum(axis=0)).all() and (t==x).all()
    print('verified',dtype)
print('COMM_OK',flush=True)
