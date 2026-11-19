#define F(name, s) extern "C" __global__ void name(unsigned *g) { __shared__ unsigned sm[128]; unsigned v0,v1,v2,v3; \
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3) : "r"((unsigned)__cvta_generic_to_shared(sm + threadIdx.x*4)) : "memory"); \
  asm volatile(s ::: "memory"); \
  asm volatile("st.global.u32 [%0], %1;" :: "l"(g + threadIdx.x), "r"(v0^v1^v2^v3) : "memory"); }
F(k_proxy_async, "fence.proxy.async;")
F(k_proxy_async_cta, "fence.proxy.async.shared::cta;")
F(k_async_rdrel, "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;")
F(k_async_rel_cta, "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;")
F(k_proxy_alias, "fence.proxy.alias;")
F(k_alias_rel, "fence.proxy.alias.release.sys;")
F(k_alias_acq, "fence.proxy.alias.acquire.sys;")
F(k_alias_rdrel, "fence.alias.sync_restrict::read.release.sys;")
F(k_acqrel_sys, "fence.acq_rel.sys;")
F(k_acquire_sys, "fence.acquire.sys;")
