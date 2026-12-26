// A kernel of our own that touches no memory. It only has to be recognised again.
	s_nop 0
	s_movk_i32 s16, 0x4d4f
	s_movk_i32 s17, 0x4531
	v_mov_b32_e32 v1, 0x4d4f4501
	v_mov_b32_e32 v2, 0x4d4f4502
	v_mov_b32_e32 v3, 0x4d4f4503
	v_xor_b32_e32 v4, v1, v2
	v_xor_b32_e32 v5, v4, v3
	s_nop 0
	s_endpgm
