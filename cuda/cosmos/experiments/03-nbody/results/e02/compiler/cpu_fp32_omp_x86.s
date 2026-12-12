000000000000f5c0 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]>:
    f5c0:	endbr64
    f5c4:	push   %rbp
    f5c5:	mov    %rsp,%rbp
    f5c8:	push   %r15
    f5ca:	push   %r14
    f5cc:	push   %r13
    f5ce:	push   %r12
    f5d0:	push   %rbx
    f5d1:	mov    %rdi,%r12
    f5d4:	and    $0xffffffffffffffe0,%rsp
    f5d8:	sub    $0xa0,%rsp
    f5df:	mov    0x8(%rdi),%rbx
    f5e3:	mov    %fs:0x28,%rax
    f5ec:	mov    %rax,0x98(%rsp)
    f5f4:	xor    %eax,%eax
    f5f6:	call   ace0 <omp_get_num_threads@plt>
    f5fb:	mov    %eax,%r13d
    f5fe:	call   aae0 <omp_get_thread_num@plt>
    f603:	movslq %eax,%rcx
    f606:	mov    %rbx,%rax
    f609:	movslq %r13d,%rsi
    f60c:	cqto
    f60e:	idiv   %rsi
    f611:	cmp    %rdx,%rcx
    f614:	jl     fc0f <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x64f>
    f61a:	imul   %rax,%rcx
    f61e:	add    %rcx,%rdx
    f621:	add    %rdx,%rax
    f624:	cmp    %rax,%rdx
    f627:	jge    fbe5 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x625>
    f62d:	vmovss 0x919d3(%rip),%xmm14        # a1008 <_IO_stdin_used+0x8>
    f635:	mov    (%r12),%r9
    f639:	lea    0x20(%rsp),%r14
    f63e:	mov    %rbx,%r11
    f641:	vbroadcastss 0x919ba(%rip),%ymm13        # a1004 <_IO_stdin_used+0x4>
    f64a:	mov    %r14,0x10(%rsp)
    f64f:	lea    0x40(%rsp),%r14
    f654:	mov    0x28(%r12),%r8
    f659:	mov    %r14,0x8(%rsp)
    f65e:	mov    0x20(%r12),%rdi
    f663:	shr    $0x3,%r11
    f667:	mov    %rbx,%r15
    f66a:	mov    0x18(%r12),%rsi
    f66f:	shl    $0x5,%r11
    f673:	and    $0xfffffffffffffff8,%r15
    f677:	lea    0x60(%rsp),%r13
    f67c:	mov    0x10(%r12),%rcx
    f681:	mov    (%r9),%r14
    f684:	vxorps %xmm15,%xmm15,%xmm15
    f689:	vbroadcastss %xmm14,%ymm12
    f68e:	xchg   %ax,%ax
    f690:	mov    0x10(%rsp),%r10
    f695:	vpxor  %xmm7,%xmm7,%xmm7
    f699:	vmovss (%rcx,%rdx,4),%xmm8
    f69e:	vmovss (%rsi,%rdx,4),%xmm4
    f6a3:	vmovss (%rdi,%rdx,4),%xmm3
    f6a8:	vmovdqa %ymm7,0x0(%r13)
    f6ae:	vmovdqa %ymm7,(%r10)
    f6b3:	mov    0x8(%rsp),%r10
    f6b8:	vmovdqa %ymm7,(%r10)
    f6bd:	test   %rbx,%rbx
    f6c0:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f6c6:	cmp    $0x7,%rbx
    f6ca:	jle    fc07 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x647>
    f6d0:	vxorps %xmm7,%xmm7,%xmm7
    f6d4:	vbroadcastss %xmm8,%ymm9
    f6d9:	vbroadcastss %xmm4,%ymm10
    f6de:	vbroadcastss %xmm3,%ymm11
    f6e3:	xor    %r9d,%r9d
    f6e6:	vmovaps %ymm7,%ymm6
    f6ea:	vmovaps %ymm7,%ymm5
    f6ee:	vmovss %xmm8,0x1c(%rsp)
    f6f4:	vmovss %xmm4,0x18(%rsp)
    f6fa:	nopw   0x0(%rax,%rax,1)
    f700:	vmovups (%rcx,%r9,1),%ymm4
    f706:	vmovups (%rdi,%r9,1),%ymm1
    f70c:	vsubps %ymm9,%ymm4,%ymm8
    f711:	vmovups (%rsi,%r9,1),%ymm4
    f717:	vsubps %ymm11,%ymm1,%ymm2
    f71c:	vsubps %ymm10,%ymm4,%ymm4
    f721:	vmulps %ymm4,%ymm4,%ymm0
    f725:	vfmadd231ps %ymm8,%ymm8,%ymm0
    f72a:	vfmadd231ps %ymm2,%ymm2,%ymm0
    f72f:	vaddps %ymm13,%ymm0,%ymm0
    f734:	vsqrtps %ymm0,%ymm0
    f738:	vdivps %ymm0,%ymm12,%ymm0
    f73c:	vmulps (%r8,%r9,1),%ymm0,%ymm1
    f742:	add    $0x20,%r9
    f746:	vmulps %ymm0,%ymm1,%ymm1
    f74a:	vmulps %ymm0,%ymm1,%ymm1
    f74e:	vfmadd231ps %ymm1,%ymm8,%ymm7
    f753:	vfmadd231ps %ymm1,%ymm4,%ymm6
    f758:	vfmadd231ps %ymm1,%ymm2,%ymm5
    f75d:	cmp    %r9,%r11
    f760:	jne    f700 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x140>
    f762:	vmovss 0x1c(%rsp),%xmm8
    f768:	vmovss 0x18(%rsp),%xmm4
    f76e:	vmovaps %ymm7,0x60(%rsp)
    f774:	vmovaps %ymm6,0x40(%rsp)
    f77a:	vmovaps %ymm5,0x20(%rsp)
    f780:	cmp    %r15,%rbx
    f783:	je     faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f789:	mov    %r15,%r10
    f78c:	lea    0x0(,%r10,4),%r9
    f794:	lea    0x1(%r10),%r12
    f798:	vmovss (%rsi,%r9,1),%xmm1
    f79e:	vmovss (%rcx,%r9,1),%xmm2
    f7a4:	vmovss (%rdi,%r9,1),%xmm6
    f7aa:	vsubss %xmm4,%xmm1,%xmm1
    f7ae:	vsubss %xmm8,%xmm2,%xmm2
    f7b3:	vsubss %xmm3,%xmm6,%xmm6
    f7b7:	vmulss %xmm1,%xmm1,%xmm0
    f7bb:	vfmadd231ss %xmm2,%xmm2,%xmm0
    f7c0:	vfmadd231ss %xmm6,%xmm6,%xmm0
    f7c5:	vaddss 0x91837(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    f7cd:	vsqrtss %xmm0,%xmm0,%xmm0
    f7d1:	vdivss %xmm0,%xmm14,%xmm0
    f7d5:	vmulss (%r8,%r9,1),%xmm0,%xmm5
    f7db:	vmulss %xmm0,%xmm5,%xmm5
    f7df:	vmulss %xmm0,%xmm5,%xmm5
    f7e3:	vfmadd213ss 0x60(%rsp),%xmm5,%xmm2
    f7ea:	vfmadd213ss 0x40(%rsp),%xmm5,%xmm1
    f7f1:	vfmadd213ss 0x20(%rsp),%xmm6,%xmm5
    f7f8:	vmovss %xmm2,0x60(%rsp)
    f7fe:	vmovss %xmm1,0x40(%rsp)
    f804:	vmovss %xmm5,0x20(%rsp)
    f80a:	cmp    %r12,%rbx
    f80d:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f813:	vmovss 0x4(%rsi,%r9,1),%xmm7
    f81a:	lea    0x2(%r10),%r12
    f81e:	vmovss 0x4(%rcx,%r9,1),%xmm9
    f825:	vmovss 0x4(%rdi,%r9,1),%xmm6
    f82c:	vsubss %xmm4,%xmm7,%xmm7
    f830:	vsubss %xmm8,%xmm9,%xmm9
    f835:	vsubss %xmm3,%xmm6,%xmm6
    f839:	vmulss %xmm7,%xmm7,%xmm0
    f83d:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f842:	vfmadd231ss %xmm6,%xmm6,%xmm0
    f847:	vaddss 0x917b5(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    f84f:	vsqrtss %xmm0,%xmm0,%xmm0
    f853:	vdivss %xmm0,%xmm14,%xmm0
    f857:	vmulss 0x4(%r8,%r9,1),%xmm0,%xmm10
    f85e:	vmulss %xmm0,%xmm10,%xmm10
    f862:	vmulss %xmm0,%xmm10,%xmm0
    f866:	vfmadd231ss %xmm0,%xmm9,%xmm2
    f86b:	vfmadd231ss %xmm0,%xmm7,%xmm1
    f870:	vfmadd231ss %xmm0,%xmm6,%xmm5
    f875:	vmovss %xmm2,0x60(%rsp)
    f87b:	vmovss %xmm1,0x40(%rsp)
    f881:	vmovss %xmm5,0x20(%rsp)
    f887:	cmp    %r12,%rbx
    f88a:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f890:	vmovss 0x8(%rsi,%r9,1),%xmm6
    f897:	lea    0x3(%r10),%r12
    f89b:	vmovss 0x8(%rcx,%r9,1),%xmm7
    f8a2:	vmovss 0x8(%rdi,%r9,1),%xmm9
    f8a9:	vsubss %xmm4,%xmm6,%xmm6
    f8ad:	vsubss %xmm8,%xmm7,%xmm7
    f8b2:	vsubss %xmm3,%xmm9,%xmm9
    f8b6:	vmulss %xmm6,%xmm6,%xmm0
    f8ba:	vfmadd231ss %xmm7,%xmm7,%xmm0
    f8bf:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f8c4:	vaddss 0x91738(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    f8cc:	vsqrtss %xmm0,%xmm0,%xmm0
    f8d0:	vdivss %xmm0,%xmm14,%xmm0
    f8d4:	vmulss 0x8(%r8,%r9,1),%xmm0,%xmm10
    f8db:	vmulss %xmm0,%xmm10,%xmm10
    f8df:	vmulss %xmm0,%xmm10,%xmm0
    f8e3:	vfmadd132ss %xmm0,%xmm1,%xmm6
    f8e8:	vfmadd132ss %xmm0,%xmm2,%xmm7
    f8ed:	vmovaps %xmm9,%xmm1
    f8f1:	vfmadd132ss %xmm0,%xmm5,%xmm1
    f8f6:	vmovss %xmm7,0x60(%rsp)
    f8fc:	vmovss %xmm6,0x40(%rsp)
    f902:	vmovss %xmm1,0x20(%rsp)
    f908:	cmp    %r12,%rbx
    f90b:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f911:	vmovss 0xc(%rsi,%r9,1),%xmm2
    f918:	lea    0x4(%r10),%r12
    f91c:	vmovss 0xc(%rcx,%r9,1),%xmm5
    f923:	vmovss 0xc(%rdi,%r9,1),%xmm9
    f92a:	vsubss %xmm4,%xmm2,%xmm2
    f92e:	vsubss %xmm8,%xmm5,%xmm5
    f933:	vsubss %xmm3,%xmm9,%xmm9
    f937:	vmulss %xmm2,%xmm2,%xmm0
    f93b:	vfmadd231ss %xmm5,%xmm5,%xmm0
    f940:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f945:	vaddss 0x916b7(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    f94d:	vsqrtss %xmm0,%xmm0,%xmm0
    f951:	vdivss %xmm0,%xmm14,%xmm0
    f955:	vmulss 0xc(%r8,%r9,1),%xmm0,%xmm10
    f95c:	vmulss %xmm0,%xmm10,%xmm10
    f960:	vmulss %xmm0,%xmm10,%xmm0
    f964:	vfmadd132ss %xmm0,%xmm7,%xmm5
    f969:	vfmadd132ss %xmm0,%xmm6,%xmm2
    f96e:	vfmadd231ss %xmm0,%xmm9,%xmm1
    f973:	vmovss %xmm5,0x60(%rsp)
    f979:	vmovss %xmm2,0x40(%rsp)
    f97f:	vmovss %xmm1,0x20(%rsp)
    f985:	cmp    %r12,%rbx
    f988:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    f98e:	vmovss 0x10(%rsi,%r9,1),%xmm6
    f995:	lea    0x5(%r10),%r12
    f999:	vmovss 0x10(%rcx,%r9,1),%xmm7
    f9a0:	vmovss 0x10(%rdi,%r9,1),%xmm9
    f9a7:	vsubss %xmm4,%xmm6,%xmm6
    f9ab:	vsubss %xmm8,%xmm7,%xmm7
    f9b0:	vsubss %xmm3,%xmm9,%xmm9
    f9b4:	vmulss %xmm6,%xmm6,%xmm0
    f9b8:	vfmadd231ss %xmm7,%xmm7,%xmm0
    f9bd:	vfmadd231ss %xmm9,%xmm9,%xmm0
    f9c2:	vaddss 0x9163a(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    f9ca:	vsqrtss %xmm0,%xmm0,%xmm0
    f9ce:	vdivss %xmm0,%xmm14,%xmm0
    f9d2:	vmulss 0x10(%r8,%r9,1),%xmm0,%xmm10
    f9d9:	vmulss %xmm0,%xmm10,%xmm10
    f9dd:	vmulss %xmm0,%xmm10,%xmm0
    f9e1:	vfmadd132ss %xmm0,%xmm5,%xmm7
    f9e6:	vfmadd132ss %xmm0,%xmm2,%xmm6
    f9eb:	vfmadd231ss %xmm0,%xmm9,%xmm1
    f9f0:	vmovss %xmm7,0x60(%rsp)
    f9f6:	vmovss %xmm6,0x40(%rsp)
    f9fc:	vmovss %xmm1,0x20(%rsp)
    fa02:	cmp    %r12,%rbx
    fa05:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    fa0b:	vmovss 0x14(%rsi,%r9,1),%xmm2
    fa12:	add    $0x6,%r10
    fa16:	vmovss 0x14(%rcx,%r9,1),%xmm5
    fa1d:	vmovss 0x14(%rdi,%r9,1),%xmm9
    fa24:	vsubss %xmm4,%xmm2,%xmm2
    fa28:	vsubss %xmm8,%xmm5,%xmm5
    fa2d:	vsubss %xmm3,%xmm9,%xmm9
    fa31:	vmulss %xmm2,%xmm2,%xmm0
    fa35:	vfmadd231ss %xmm5,%xmm5,%xmm0
    fa3a:	vfmadd231ss %xmm9,%xmm9,%xmm0
    fa3f:	vaddss 0x915bd(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    fa47:	vsqrtss %xmm0,%xmm0,%xmm0
    fa4b:	vdivss %xmm0,%xmm14,%xmm0
    fa4f:	vmulss 0x14(%r8,%r9,1),%xmm0,%xmm10
    fa56:	vmulss %xmm0,%xmm10,%xmm10
    fa5a:	vmulss %xmm0,%xmm10,%xmm0
    fa5e:	vfmadd132ss %xmm0,%xmm7,%xmm5
    fa63:	vfmadd132ss %xmm0,%xmm6,%xmm2
    fa68:	vfmadd231ss %xmm0,%xmm9,%xmm1
    fa6d:	vmovss %xmm5,0x60(%rsp)
    fa73:	vmovss %xmm2,0x40(%rsp)
    fa79:	vmovss %xmm1,0x20(%rsp)
    fa7f:	cmp    %r10,%rbx
    fa82:	jle    faf4 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x534>
    fa84:	vmovss 0x18(%rsi,%r9,1),%xmm0
    fa8b:	vmovss 0x18(%rcx,%r9,1),%xmm6
    fa92:	vsubss %xmm4,%xmm0,%xmm4
    fa96:	vmovss 0x18(%rdi,%r9,1),%xmm0
    fa9d:	vsubss %xmm8,%xmm6,%xmm6
    faa2:	vsubss %xmm3,%xmm0,%xmm3
    faa6:	vmulss %xmm4,%xmm4,%xmm0
    faaa:	vfmadd231ss %xmm6,%xmm6,%xmm0
    faaf:	vfmadd231ss %xmm3,%xmm3,%xmm0
    fab4:	vaddss 0x91548(%rip),%xmm0,%xmm0        # a1004 <_IO_stdin_used+0x4>
    fabc:	vsqrtss %xmm0,%xmm0,%xmm0
    fac0:	vdivss %xmm0,%xmm14,%xmm0
    fac4:	vmulss 0x18(%r8,%r9,1),%xmm0,%xmm7
    facb:	vmulss %xmm0,%xmm7,%xmm7
    facf:	vmulss %xmm0,%xmm7,%xmm0
    fad3:	vfmadd132ss %xmm0,%xmm5,%xmm6
    fad8:	vfmadd132ss %xmm0,%xmm2,%xmm4
    fadd:	vfmadd132ss %xmm0,%xmm1,%xmm3
    fae2:	vmovss %xmm6,0x60(%rsp)
    fae8:	vmovss %xmm4,0x40(%rsp)
    faee:	vmovss %xmm3,0x20(%rsp)
    faf4:	vmovss 0x60(%rsp),%xmm0
    fafa:	vxorps %xmm3,%xmm3,%xmm3
    fafe:	mov    %rdx,%r9
    fb01:	inc    %rdx
    fb04:	vinsertps $0x10,0x40(%rsp),%xmm0,%xmm0
    fb0c:	vmovss 0x64(%rsp),%xmm2
    fb12:	shl    $0x4,%r9
    fb16:	vinsertps $0x10,0x44(%rsp),%xmm2,%xmm2
    fb1e:	vaddss 0x20(%rsp),%xmm3,%xmm1
    fb24:	add    %r14,%r9
    fb27:	movl   $0x0,0xc(%r9)
    fb2f:	vaddss 0x24(%rsp),%xmm1,%xmm1
    fb35:	vaddss 0x28(%rsp),%xmm1,%xmm1
    fb3b:	vaddps %xmm15,%xmm0,%xmm0
    fb40:	vaddss 0x2c(%rsp),%xmm1,%xmm1
    fb46:	vaddps %xmm2,%xmm0,%xmm0
    fb4a:	vmovss 0x68(%rsp),%xmm2
    fb50:	vinsertps $0x10,0x48(%rsp),%xmm2,%xmm2
    fb58:	vaddss 0x30(%rsp),%xmm1,%xmm1
    fb5e:	vaddss 0x34(%rsp),%xmm1,%xmm1
    fb64:	vaddss 0x38(%rsp),%xmm1,%xmm1
    fb6a:	vaddps %xmm2,%xmm0,%xmm0
    fb6e:	vmovss 0x6c(%rsp),%xmm2
    fb74:	vinsertps $0x10,0x4c(%rsp),%xmm2,%xmm2
    fb7c:	vaddss 0x3c(%rsp),%xmm1,%xmm1
    fb82:	vaddps %xmm2,%xmm0,%xmm0
    fb86:	vmovss 0x70(%rsp),%xmm2
    fb8c:	vinsertps $0x10,0x50(%rsp),%xmm2,%xmm2
    fb94:	vmovss %xmm1,0x8(%r9)
    fb9a:	vaddps %xmm2,%xmm0,%xmm0
    fb9e:	vmovss 0x74(%rsp),%xmm2
    fba4:	vinsertps $0x10,0x54(%rsp),%xmm2,%xmm2
    fbac:	vaddps %xmm2,%xmm0,%xmm0
    fbb0:	vmovss 0x78(%rsp),%xmm2
    fbb6:	vinsertps $0x10,0x58(%rsp),%xmm2,%xmm2
    fbbe:	vaddps %xmm2,%xmm0,%xmm0
    fbc2:	vmovss 0x7c(%rsp),%xmm2
    fbc8:	vinsertps $0x10,0x5c(%rsp),%xmm2,%xmm2
    fbd0:	vaddps %xmm2,%xmm0,%xmm0
    fbd4:	vmovlps %xmm0,(%r9)
    fbd9:	cmp    %rdx,%rax
    fbdc:	jne    f690 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0xd0>
    fbe2:	vzeroupper
    fbe5:	mov    0x98(%rsp),%rax
    fbed:	sub    %fs:0x28,%rax
    fbf6:	jne    fc19 <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x659>
    fbf8:	lea    -0x28(%rbp),%rsp
    fbfc:	pop    %rbx
    fbfd:	pop    %r12
    fbff:	pop    %r13
    fc01:	pop    %r14
    fc03:	pop    %r15
    fc05:	pop    %rbp
    fc06:	ret
    fc07:	xor    %r10d,%r10d
    fc0a:	jmp    f78c <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x1cc>
    fc0f:	inc    %rax
    fc12:	xor    %edx,%edx
    fc14:	jmp    f61a <(anonymous namespace)::cpu_fp32_omp((anonymous namespace)::SoA const&, std::vector<float4, std::allocator<float4> >&) [clone ._omp_fn.0]+0x5a>
    fc19:	call   a6c0 <__stack_chk_fail@plt>
    fc1e:	xchg   %ax,%ax
