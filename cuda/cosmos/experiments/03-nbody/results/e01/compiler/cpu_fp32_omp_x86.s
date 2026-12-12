000000000000ee40 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]>:
    ee40:	endbr64
    ee44:	push   %rbp
    ee45:	mov    %rsp,%rbp
    ee48:	push   %r15
    ee4a:	push   %r14
    ee4c:	push   %r13
    ee4e:	push   %r12
    ee50:	push   %rbx
    ee51:	mov    %rdi,%r12
    ee54:	and    $0xffffffffffffffe0,%rsp
    ee58:	sub    $0xa0,%rsp
    ee5f:	mov    0x8(%rdi),%rbx
    ee63:	mov    %fs:0x28,%rax
    ee6c:	mov    %rax,0x98(%rsp)
    ee74:	xor    %eax,%eax
    ee76:	call   acd0 <omp_get_num_threads@plt>
    ee7b:	mov    %eax,%r13d
    ee7e:	call   aad0 <omp_get_thread_num@plt>
    ee83:	movslq %eax,%rcx
    ee86:	mov    %rbx,%rax
    ee89:	movslq %r13d,%rsi
    ee8c:	cqto
    ee8e:	idiv   %rsi
    ee91:	cmp    %rdx,%rcx
    ee94:	jl     f48f <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x64f>
    ee9a:	imul   %rax,%rcx
    ee9e:	add    %rcx,%rdx
    eea1:	add    %rdx,%rax
    eea4:	cmp    %rax,%rdx
    eea7:	jge    f465 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x625>
    eead:	vmovss 0x8f153(%rip),%xmm14        # 9e008 <_IO_stdin_used+0x8>
    eeb5:	mov    (%r12),%r9
    eeb9:	lea    0x20(%rsp),%r14
    eebe:	mov    %rbx,%r11
    eec1:	vbroadcastss 0x8f13a(%rip),%ymm13        # 9e004 <_IO_stdin_used+0x4>
    eeca:	mov    %r14,0x10(%rsp)
    eecf:	lea    0x40(%rsp),%r14
    eed4:	mov    0x28(%r12),%r8
    eed9:	mov    %r14,0x8(%rsp)
    eede:	mov    0x20(%r12),%rdi
    eee3:	shr    $0x3,%r11
    eee7:	mov    %rbx,%r15
    eeea:	mov    0x18(%r12),%rsi
    eeef:	shl    $0x5,%r11
    eef3:	and    $0xfffffffffffffff8,%r15
    eef7:	lea    0x60(%rsp),%r13
    eefc:	mov    0x10(%r12),%rcx
    ef01:	mov    (%r9),%r14
    ef04:	vxorps %xmm15,%xmm15,%xmm15
    ef09:	vbroadcastss %xmm14,%ymm12
    ef0e:	xchg   %ax,%ax
    ef10:	mov    0x10(%rsp),%r10
    ef15:	vpxor  %xmm7,%xmm7,%xmm7
    ef19:	vmovss (%rcx,%rdx,4),%xmm8
    ef1e:	vmovss (%rsi,%rdx,4),%xmm4
    ef23:	vmovss (%rdi,%rdx,4),%xmm3
    ef28:	vmovdqa %ymm7,0x0(%r13)
    ef2e:	vmovdqa %ymm7,(%r10)
    ef33:	mov    0x8(%rsp),%r10
    ef38:	vmovdqa %ymm7,(%r10)
    ef3d:	test   %rbx,%rbx
    ef40:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    ef46:	cmp    $0x7,%rbx
    ef4a:	jle    f487 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x647>
    ef50:	vxorps %xmm7,%xmm7,%xmm7
    ef54:	vbroadcastss %xmm8,%ymm9
    ef59:	vbroadcastss %xmm4,%ymm10
    ef5e:	vbroadcastss %xmm3,%ymm11
    ef63:	xor    %r9d,%r9d
    ef66:	vmovaps %ymm7,%ymm6
    ef6a:	vmovaps %ymm7,%ymm5
    ef6e:	vmovss %xmm8,0x1c(%rsp)
    ef74:	vmovss %xmm4,0x18(%rsp)
    ef7a:	nopw   0x0(%rax,%rax,1)
    ef80:	vmovups (%rcx,%r9,1),%ymm4
    ef86:	vmovups (%rdi,%r9,1),%ymm1
    ef8c:	vsubps %ymm9,%ymm4,%ymm8
    ef91:	vmovups (%rsi,%r9,1),%ymm4
    ef97:	vsubps %ymm11,%ymm1,%ymm2
    ef9c:	vsubps %ymm10,%ymm4,%ymm4
    efa1:	vmulps %ymm4,%ymm4,%ymm0
    efa5:	vfmadd231ps %ymm8,%ymm8,%ymm0
    efaa:	vfmadd231ps %ymm2,%ymm2,%ymm0
    efaf:	vaddps %ymm13,%ymm0,%ymm0
    efb4:	vsqrtps %ymm0,%ymm0
    efb8:	vdivps %ymm0,%ymm12,%ymm0
    efbc:	vmulps (%r8,%r9,1),%ymm0,%ymm1
    efc2:	add    $0x20,%r9
    efc6:	vmulps %ymm0,%ymm1,%ymm1
    efca:	vmulps %ymm0,%ymm1,%ymm1
    efce:	vfmadd231ps %ymm1,%ymm8,%ymm7
    efd3:	vfmadd231ps %ymm1,%ymm4,%ymm6
    efd8:	vfmadd231ps %ymm1,%ymm2,%ymm5
    efdd:	cmp    %r9,%r11
    efe0:	jne    ef80 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x140>
    efe2:	vmovss 0x1c(%rsp),%xmm8
    efe8:	vmovss 0x18(%rsp),%xmm4
    efee:	vmovaps %ymm7,0x60(%rsp)
    eff4:	vmovaps %ymm6,0x40(%rsp)
    effa:	vmovaps %ymm5,0x20(%rsp)
    f000:	cmp    %r15,%rbx
    f003:	je     f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f009:	mov    %r15,%r10
    f00c:	lea    0x0(,%r10,4),%r9
    f014:	lea    0x1(%r10),%r12
    f018:	vmovss (%rsi,%r9,1),%xmm1
    f01e:	vmovss (%rcx,%r9,1),%xmm2
    f024:	vmovss (%rdi,%r9,1),%xmm6
    f02a:	vsubss %xmm4,%xmm1,%xmm1
    f02e:	vsubss %xmm8,%xmm2,%xmm2
    f033:	vsubss %xmm3,%xmm6,%xmm6
    f037:	vmulss %xmm1,%xmm1,%xmm0
    f03b:	vfmadd231ss %xmm2,%xmm2,%xmm0
    f040:	vfmadd231ss %xmm6,%xmm6,%xmm0
    f045:	vaddss 0x8efb7(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f04d:	vsqrtss %xmm0,%xmm0,%xmm0
    f051:	vdivss %xmm0,%xmm14,%xmm0
    f055:	vmulss (%r8,%r9,1),%xmm0,%xmm5
    f05b:	vmulss %xmm0,%xmm5,%xmm5
    f05f:	vmulss %xmm0,%xmm5,%xmm5
    f063:	vfmadd213ss 0x60(%rsp),%xmm5,%xmm2
    f06a:	vfmadd213ss 0x40(%rsp),%xmm5,%xmm1
    f071:	vfmadd213ss 0x20(%rsp),%xmm6,%xmm5
    f078:	vmovss %xmm2,0x60(%rsp)
    f07e:	vmovss %xmm1,0x40(%rsp)
    f084:	vmovss %xmm5,0x20(%rsp)
    f08a:	cmp    %r12,%rbx
    f08d:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f093:	vmovss 0x4(%rsi,%r9,1),%xmm7
    f09a:	lea    0x2(%r10),%r12
    f09e:	vmovss 0x4(%rcx,%r9,1),%xmm9
    f0a5:	vmovss 0x4(%rdi,%r9,1),%xmm6
    f0ac:	vsubss %xmm4,%xmm7,%xmm7
    f0b0:	vsubss %xmm8,%xmm9,%xmm9
    f0b5:	vsubss %xmm3,%xmm6,%xmm6
    f0b9:	vmulss %xmm7,%xmm7,%xmm0
    f0bd:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f0c2:	vfmadd231ss %xmm6,%xmm6,%xmm0
    f0c7:	vaddss 0x8ef35(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f0cf:	vsqrtss %xmm0,%xmm0,%xmm0
    f0d3:	vdivss %xmm0,%xmm14,%xmm0
    f0d7:	vmulss 0x4(%r8,%r9,1),%xmm0,%xmm10
    f0de:	vmulss %xmm0,%xmm10,%xmm10
    f0e2:	vmulss %xmm0,%xmm10,%xmm0
    f0e6:	vfmadd231ss %xmm0,%xmm9,%xmm2
    f0eb:	vfmadd231ss %xmm0,%xmm7,%xmm1
    f0f0:	vfmadd231ss %xmm0,%xmm6,%xmm5
    f0f5:	vmovss %xmm2,0x60(%rsp)
    f0fb:	vmovss %xmm1,0x40(%rsp)
    f101:	vmovss %xmm5,0x20(%rsp)
    f107:	cmp    %r12,%rbx
    f10a:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f110:	vmovss 0x8(%rsi,%r9,1),%xmm6
    f117:	lea    0x3(%r10),%r12
    f11b:	vmovss 0x8(%rcx,%r9,1),%xmm7
    f122:	vmovss 0x8(%rdi,%r9,1),%xmm9
    f129:	vsubss %xmm4,%xmm6,%xmm6
    f12d:	vsubss %xmm8,%xmm7,%xmm7
    f132:	vsubss %xmm3,%xmm9,%xmm9
    f136:	vmulss %xmm6,%xmm6,%xmm0
    f13a:	vfmadd231ss %xmm7,%xmm7,%xmm0
    f13f:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f144:	vaddss 0x8eeb8(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f14c:	vsqrtss %xmm0,%xmm0,%xmm0
    f150:	vdivss %xmm0,%xmm14,%xmm0
    f154:	vmulss 0x8(%r8,%r9,1),%xmm0,%xmm10
    f15b:	vmulss %xmm0,%xmm10,%xmm10
    f15f:	vmulss %xmm0,%xmm10,%xmm0
    f163:	vfmadd132ss %xmm0,%xmm1,%xmm6
    f168:	vfmadd132ss %xmm0,%xmm2,%xmm7
    f16d:	vmovaps %xmm9,%xmm1
    f171:	vfmadd132ss %xmm0,%xmm5,%xmm1
    f176:	vmovss %xmm7,0x60(%rsp)
    f17c:	vmovss %xmm6,0x40(%rsp)
    f182:	vmovss %xmm1,0x20(%rsp)
    f188:	cmp    %r12,%rbx
    f18b:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f191:	vmovss 0xc(%rsi,%r9,1),%xmm2
    f198:	lea    0x4(%r10),%r12
    f19c:	vmovss 0xc(%rcx,%r9,1),%xmm5
    f1a3:	vmovss 0xc(%rdi,%r9,1),%xmm9
    f1aa:	vsubss %xmm4,%xmm2,%xmm2
    f1ae:	vsubss %xmm8,%xmm5,%xmm5
    f1b3:	vsubss %xmm3,%xmm9,%xmm9
    f1b7:	vmulss %xmm2,%xmm2,%xmm0
    f1bb:	vfmadd231ss %xmm5,%xmm5,%xmm0
    f1c0:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f1c5:	vaddss 0x8ee37(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f1cd:	vsqrtss %xmm0,%xmm0,%xmm0
    f1d1:	vdivss %xmm0,%xmm14,%xmm0
    f1d5:	vmulss 0xc(%r8,%r9,1),%xmm0,%xmm10
    f1dc:	vmulss %xmm0,%xmm10,%xmm10
    f1e0:	vmulss %xmm0,%xmm10,%xmm0
    f1e4:	vfmadd132ss %xmm0,%xmm7,%xmm5
    f1e9:	vfmadd132ss %xmm0,%xmm6,%xmm2
    f1ee:	vfmadd231ss %xmm0,%xmm9,%xmm1
    f1f3:	vmovss %xmm5,0x60(%rsp)
    f1f9:	vmovss %xmm2,0x40(%rsp)
    f1ff:	vmovss %xmm1,0x20(%rsp)
    f205:	cmp    %r12,%rbx
    f208:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f20e:	vmovss 0x10(%rsi,%r9,1),%xmm6
    f215:	lea    0x5(%r10),%r12
    f219:	vmovss 0x10(%rcx,%r9,1),%xmm7
    f220:	vmovss 0x10(%rdi,%r9,1),%xmm9
    f227:	vsubss %xmm4,%xmm6,%xmm6
    f22b:	vsubss %xmm8,%xmm7,%xmm7
    f230:	vsubss %xmm3,%xmm9,%xmm9
    f234:	vmulss %xmm6,%xmm6,%xmm0
    f238:	vfmadd231ss %xmm7,%xmm7,%xmm0
    f23d:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f242:	vaddss 0x8edba(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f24a:	vsqrtss %xmm0,%xmm0,%xmm0
    f24e:	vdivss %xmm0,%xmm14,%xmm0
    f252:	vmulss 0x10(%r8,%r9,1),%xmm0,%xmm10
    f259:	vmulss %xmm0,%xmm10,%xmm10
    f25d:	vmulss %xmm0,%xmm10,%xmm0
    f261:	vfmadd132ss %xmm0,%xmm5,%xmm7
    f266:	vfmadd132ss %xmm0,%xmm2,%xmm6
    f26b:	vfmadd231ss %xmm0,%xmm9,%xmm1
    f270:	vmovss %xmm7,0x60(%rsp)
    f276:	vmovss %xmm6,0x40(%rsp)
    f27c:	vmovss %xmm1,0x20(%rsp)
    f282:	cmp    %r12,%rbx
    f285:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f28b:	vmovss 0x14(%rsi,%r9,1),%xmm2
    f292:	add    $0x6,%r10
    f296:	vmovss 0x14(%rcx,%r9,1),%xmm5
    f29d:	vmovss 0x14(%rdi,%r9,1),%xmm9
    f2a4:	vsubss %xmm4,%xmm2,%xmm2
    f2a8:	vsubss %xmm8,%xmm5,%xmm5
    f2ad:	vsubss %xmm3,%xmm9,%xmm9
    f2b1:	vmulss %xmm2,%xmm2,%xmm0
    f2b5:	vfmadd231ss %xmm5,%xmm5,%xmm0
    f2ba:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f2bf:	vaddss 0x8ed3d(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f2c7:	vsqrtss %xmm0,%xmm0,%xmm0
    f2cb:	vdivss %xmm0,%xmm14,%xmm0
    f2cf:	vmulss 0x14(%r8,%r9,1),%xmm0,%xmm10
    f2d6:	vmulss %xmm0,%xmm10,%xmm10
    f2da:	vmulss %xmm0,%xmm10,%xmm0
    f2de:	vfmadd132ss %xmm0,%xmm7,%xmm5
    f2e3:	vfmadd132ss %xmm0,%xmm6,%xmm2
    f2e8:	vfmadd231ss %xmm0,%xmm9,%xmm1
    f2ed:	vmovss %xmm5,0x60(%rsp)
    f2f3:	vmovss %xmm2,0x40(%rsp)
    f2f9:	vmovss %xmm1,0x20(%rsp)
    f2ff:	cmp    %r10,%rbx
    f302:	jle    f374 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f304:	vmovss 0x18(%rsi,%r9,1),%xmm0
    f30b:	vmovss 0x18(%rcx,%r9,1),%xmm6
    f312:	vsubss %xmm4,%xmm0,%xmm4
    f316:	vmovss 0x18(%rdi,%r9,1),%xmm0
    f31d:	vsubss %xmm8,%xmm6,%xmm6
    f322:	vsubss %xmm3,%xmm0,%xmm3
    f326:	vmulss %xmm4,%xmm4,%xmm0
    f32a:	vfmadd231ss %xmm6,%xmm6,%xmm0
    f32f:	vfmadd231ss %xmm3,%xmm3,%xmm0
    f334:	vaddss 0x8ecc8(%rip),%xmm0,%xmm0        # 9e004 <_IO_stdin_used+0x4>
    f33c:	vsqrtss %xmm0,%xmm0,%xmm0
    f340:	vdivss %xmm0,%xmm14,%xmm0
    f344:	vmulss 0x18(%r8,%r9,1),%xmm0,%xmm7
    f34b:	vmulss %xmm0,%xmm7,%xmm7
    f34f:	vmulss %xmm0,%xmm7,%xmm0
    f353:	vfmadd132ss %xmm0,%xmm5,%xmm6
    f358:	vfmadd132ss %xmm0,%xmm2,%xmm4
    f35d:	vfmadd132ss %xmm0,%xmm1,%xmm3
    f362:	vmovss %xmm6,0x60(%rsp)
    f368:	vmovss %xmm4,0x40(%rsp)
    f36e:	vmovss %xmm3,0x20(%rsp)
    f374:	vmovss 0x60(%rsp),%xmm0
    f37a:	vxorps %xmm3,%xmm3,%xmm3
    f37e:	mov    %rdx,%r9
    f381:	inc    %rdx
    f384:	vinsertps $0x10,0x40(%rsp),%xmm0,%xmm0
    f38c:	vmovss 0x64(%rsp),%xmm2
    f392:	shl    $0x4,%r9
    f396:	vinsertps $0x10,0x44(%rsp),%xmm2,%xmm2
    f39e:	vaddss 0x20(%rsp),%xmm3,%xmm1
    f3a4:	add    %r14,%r9
    f3a7:	movl   $0x0,0xc(%r9)
    f3af:	vaddss 0x24(%rsp),%xmm1,%xmm1
    f3b5:	vaddss 0x28(%rsp),%xmm1,%xmm1
    f3bb:	vaddps %xmm15,%xmm0,%xmm0
    f3c0:	vaddss 0x2c(%rsp),%xmm1,%xmm1
    f3c6:	vaddps %xmm2,%xmm0,%xmm0
    f3ca:	vmovss 0x68(%rsp),%xmm2
    f3d0:	vinsertps $0x10,0x48(%rsp),%xmm2,%xmm2
    f3d8:	vaddss 0x30(%rsp),%xmm1,%xmm1
    f3de:	vaddss 0x34(%rsp),%xmm1,%xmm1
    f3e4:	vaddss 0x38(%rsp),%xmm1,%xmm1
    f3ea:	vaddps %xmm2,%xmm0,%xmm0
    f3ee:	vmovss 0x6c(%rsp),%xmm2
    f3f4:	vinsertps $0x10,0x4c(%rsp),%xmm2,%xmm2
    f3fc:	vaddss 0x3c(%rsp),%xmm1,%xmm1
    f402:	vaddps %xmm2,%xmm0,%xmm0
    f406:	vmovss 0x70(%rsp),%xmm2
    f40c:	vinsertps $0x10,0x50(%rsp),%xmm2,%xmm2
    f414:	vmovss %xmm1,0x8(%r9)
    f41a:	vaddps %xmm2,%xmm0,%xmm0
    f41e:	vmovss 0x74(%rsp),%xmm2
    f424:	vinsertps $0x10,0x54(%rsp),%xmm2,%xmm2
    f42c:	vaddps %xmm2,%xmm0,%xmm0
    f430:	vmovss 0x78(%rsp),%xmm2
    f436:	vinsertps $0x10,0x58(%rsp),%xmm2,%xmm2
    f43e:	vaddps %xmm2,%xmm0,%xmm0
    f442:	vmovss 0x7c(%rsp),%xmm2
    f448:	vinsertps $0x10,0x5c(%rsp),%xmm2,%xmm2
    f450:	vaddps %xmm2,%xmm0,%xmm0
    f454:	vmovlps %xmm0,(%r9)
    f459:	cmp    %rdx,%rax
    f45c:	jne    ef10 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0xd0>
    f462:	vzeroupper
    f465:	mov    0x98(%rsp),%rax
    f46d:	sub    %fs:0x28,%rax
    f476:	jne    f499 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x659>
    f478:	lea    -0x28(%rbp),%rsp
    f47c:	pop    %rbx
    f47d:	pop    %r12
    f47f:	pop    %r13
    f481:	pop    %r14
    f483:	pop    %r15
    f485:	pop    %rbp
    f486:	ret
    f487:	xor    %r10d,%r10d
    f48a:	jmp    f00c <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x1cc>
    f48f:	inc    %rax
    f492:	xor    %edx,%edx
    f494:	jmp    ee9a <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x5a>
    f499:	call   a6b0 <__stack_chk_fail@plt>
    f49e:	xchg   %ax,%ax
