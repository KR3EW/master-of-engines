// The same for 64 lanes: the masks are pairs of scalar registers.
	s_mov_b64 s[18:19], exec
	v_mov_b32_e32 v1, 0x4d4f6401
	v_mov_b32_e32 v2, 0x4d4f6402
	v_cmp_eq_u32_e64 s[20:21], v1, v2
	v_cndmask_b32_e64 v3, v1, v2, s[20:21]
	s_mov_b64 exec, s[18:19]
	s_endpgm
