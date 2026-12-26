// The product at the input of a GDP layer, 128 rows by 256 tokens: a first kernel of our own, not run on a chip yet.
// Written by dense.py 3072: vector registers 240, shared bytes 36864, workgroup 256.
	s_mov_b32 s52, s1
	s_movk_i32 s1, 0x8000
	s_clause 0x3
	s_load_b128 s[20:23], s[0:1], 0x0
	s_load_b128 s[24:27], s[0:1], 0x10
	s_load_b128 s[28:31], s[0:1], 0x20
	s_load_b128 s[32:35], s[0:1], 0x30
	s_waitcnt lgkmcnt(0)
	s_bitset0_b32 s21, 14
	s_lshl_b32 s52, s52, 5
	s_clause 0x1
	s_buffer_load_b32 s36, s[20:23], s52 offset:0xc
	s_buffer_load_b32 s37, s[20:23], s52 offset:0x14
	s_mul_i32 s52, s14, s10
	s_add_u32 s52, s52, s13
	s_mov_b32 s53, 0
	s_lshl_b32 s54, s11, 4
	s_sub_u32 s55, s52, s54
	s_cselect_b32 s52, s52, s55
	s_cselect_b32 s56, 0, 8
	s_add_u32 s53, s53, s56
	s_lshl_b32 s54, s11, 3
	s_sub_u32 s55, s52, s54
	s_cselect_b32 s52, s52, s55
	s_cselect_b32 s56, 0, 4
	s_add_u32 s53, s53, s56
	s_lshl_b32 s54, s11, 2
	s_sub_u32 s55, s52, s54
	s_cselect_b32 s52, s52, s55
	s_cselect_b32 s56, 0, 2
	s_add_u32 s53, s53, s56
	s_lshl_b32 s54, s11, 1
	s_sub_u32 s55, s52, s54
	s_cselect_b32 s52, s52, s55
	s_cselect_b32 s56, 0, 1
	s_add_u32 s53, s53, s56
	s_lshl_b32 s53, s53, 1
	s_sub_u32 s54, s10, s53
	s_min_u32 s54, s54, 2
	s_sub_u32 s54, s54, 1
	s_and_b32 s55, s52, s54
	s_add_u32 s46, s53, s55
	s_sub_u32 s56, s10, 1
	s_min_u32 s46, s46, s56
	s_lshl_b32 s46, s46, 8
	s_lshr_b32 s47, s52, s54
	s_sub_u32 s56, s11, 1
	s_min_u32 s47, s47, s56
	s_waitcnt lgkmcnt(0)
	s_add_u32 s47, s47, s36
	s_add_u32 s47, s47, s9
	s_lshl_b32 s47, s47, 7
	s_cmp_ge_u32 s46, s37
	s_cbranch_scc1 .Lend
	v_and_b32_e32 v224, 0x3ff, v0
	v_lshrrev_b32_e32 v225, 3, v224
	v_and_b32_e32 v226, 7, v224
	v_mul_u32_u24_e32 v234, 144, v225
	v_lshl_add_u32 v234, v226, 4, v234
	s_sub_u32 s52, s2, 1
	s_add_u32 s53, s47, 0
	v_add_nc_u32_e32 v235, s53, v225
	v_min_u32_e32 v235, s52, v235
	v_lshlrev_b32_e32 v235, 7, v235
	v_lshl_add_u32 v235, v226, 4, v235
	s_add_u32 s53, s47, 32
	v_add_nc_u32_e32 v236, s53, v225
	v_min_u32_e32 v236, s52, v236
	v_lshlrev_b32_e32 v236, 7, v236
	v_lshl_add_u32 v236, v226, 4, v236
	s_add_u32 s53, s47, 64
	v_add_nc_u32_e32 v237, s53, v225
	v_min_u32_e32 v237, s52, v237
	v_lshlrev_b32_e32 v237, 7, v237
	v_lshl_add_u32 v237, v226, 4, v237
	s_add_u32 s53, s47, 96
	v_add_nc_u32_e32 v238, s53, v225
	v_min_u32_e32 v238, s52, v238
	v_lshlrev_b32_e32 v238, 7, v238
	v_lshl_add_u32 v238, v226, 4, v238
	s_lshl_b32 s44, s3, 1
	s_lshl_b32 s45, s2, 7
	s_bfe_u32 s53, s15, 0x50014
	s_and_b32 s54, s53, 1
	s_lshl_b32 s54, s54, 6
	s_lshr_b32 s55, s53, 1
	s_lshl_b32 s55, s55, 6
	v_and_b32_e32 v227, 15, v224
	v_add_nc_u32_e32 v233, s54, v227
	v_mul_u32_u24_e32 v233, 144, v233
	s_lshl_b32 s56, s5, 1
	v_mul_u32_u24_e32 v232, s56, v227
	s_add_u32 s47, s47, s54
	s_add_u32 s46, s46, s55
	s_sub_u32 s53, s37, 1
	s_and_b32 s53, s53, -16
	s_add_u32 s40, s46, 0
	s_min_u32 s40, s40, s53
	s_mul_i32 s40, s40, s5
	s_add_u32 s40, s40, s4
	s_lshl_b32 s40, s40, 1
	s_add_u32 s41, s46, 16
	s_min_u32 s41, s41, s53
	s_mul_i32 s41, s41, s5
	s_add_u32 s41, s41, s4
	s_lshl_b32 s41, s41, 1
	s_add_u32 s42, s46, 32
	s_min_u32 s42, s42, s53
	s_mul_i32 s42, s42, s5
	s_add_u32 s42, s42, s4
	s_lshl_b32 s42, s42, 1
	s_add_u32 s43, s46, 48
	s_min_u32 s43, s43, s53
	s_mul_i32 s43, s43, s5
	s_add_u32 s43, s43, s4
	s_lshl_b32 s43, s43, 1
	s_clause 0x1
	buffer_load_b128 v[224:227], v235, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v236, s[24:27], s44 offen
	s_waitcnt vmcnt(1)
	ds_store_b128 v234, v[224:227]
	s_waitcnt vmcnt(0)
	ds_store_b128 v234, v[228:231] offset:4608
	s_clause 0x1
	buffer_load_b128 v[224:227], v237, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v238, s[24:27], s44 offen
	s_waitcnt vmcnt(1)
	ds_store_b128 v234, v[224:227] offset:9216
	s_waitcnt vmcnt(0)
	ds_store_b128 v234, v[228:231] offset:13824
	s_add_u32 s44, s44, s45
	v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v1, 0
	v_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v3, 0
	v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v5, 0
	v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v7, 0
	v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v9, 0
	v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v11, 0
	v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v13, 0
	v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v15, 0
	v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
	v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
	v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
	v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
	v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
	v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
	v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
	v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
	v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
	v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
	v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
	v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
	v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
	v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
	v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
	v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
	v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
	v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
	v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
	v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
	v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
	v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
	v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
	v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
	v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
	v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
	v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
	v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
	v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
	v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
	v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
	v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
	v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
	v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
	v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
	v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
	v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
	v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
	v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
	v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
	v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
	v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
	v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
	v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
	v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
	v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
	v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
	v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
	v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
	v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
	v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
	v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
	v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
	v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
	v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
	v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:16
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:16
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:16
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:16
	s_mov_b32 s48, 23
	.p2align 6, , 28
.Lpair:
	s_clause 0x7
	ds_load_b128 v[192:195], v233
	ds_load_b128 v[196:199], v233 offset:16
	ds_load_b128 v[200:203], v233 offset:2304
	ds_load_b128 v[204:207], v233 offset:2320
	ds_load_b128 v[208:211], v233 offset:4608
	ds_load_b128 v[212:215], v233 offset:4624
	ds_load_b128 v[216:219], v233 offset:6912
	ds_load_b128 v[220:223], v233 offset:6928
	s_clause 0x9
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:32
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:48
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:32
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:48
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:32
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:48
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:32
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:48
	buffer_load_b128 v[224:227], v235, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v236, s[24:27], s44 offen
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(16)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:32
	ds_load_b128 v[196:199], v233 offset:48
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2336
	ds_load_b128 v[204:207], v233 offset:2352
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4640
	ds_load_b128 v[212:215], v233 offset:4656
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:6944
	ds_load_b128 v[220:223], v233 offset:6960
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:64
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:80
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:64
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:80
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:64
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:80
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:64
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:80
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227] offset:18432
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:23040
	s_clause 0x1
	buffer_load_b128 v[224:227], v237, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v238, s[24:27], s44 offen
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:64
	ds_load_b128 v[196:199], v233 offset:80
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2368
	ds_load_b128 v[204:207], v233 offset:2384
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4672
	ds_load_b128 v[212:215], v233 offset:4688
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:6976
	ds_load_b128 v[220:223], v233 offset:6992
	s_clause 0x7
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:96
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:112
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:96
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:112
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:96
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:112
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:96
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:112
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227] offset:27648
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:32256
	s_add_u32 s44, s44, s45
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:96
	ds_load_b128 v[196:199], v233 offset:112
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2400
	ds_load_b128 v[204:207], v233 offset:2416
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4704
	ds_load_b128 v[212:215], v233 offset:4720
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:7008
	ds_load_b128 v[220:223], v233 offset:7024
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:128
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:144
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:128
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:144
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:128
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:144
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:128
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:144
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_waitcnt lgkmcnt(4)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_barrier
	s_clause 0x7
	ds_load_b128 v[192:195], v233 offset:18432
	ds_load_b128 v[196:199], v233 offset:18448
	ds_load_b128 v[200:203], v233 offset:20736
	ds_load_b128 v[204:207], v233 offset:20752
	ds_load_b128 v[208:211], v233 offset:23040
	ds_load_b128 v[212:215], v233 offset:23056
	ds_load_b128 v[216:219], v233 offset:25344
	ds_load_b128 v[220:223], v233 offset:25360
	s_clause 0x9
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:160
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:176
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:160
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:176
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:160
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:176
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:160
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:176
	buffer_load_b128 v[224:227], v235, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v236, s[24:27], s44 offen
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(16)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18464
	ds_load_b128 v[196:199], v233 offset:18480
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20768
	ds_load_b128 v[204:207], v233 offset:20784
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23072
	ds_load_b128 v[212:215], v233 offset:23088
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25376
	ds_load_b128 v[220:223], v233 offset:25392
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:192
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:208
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:192
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:208
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:192
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:208
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:192
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:208
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227]
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:4608
	s_clause 0x1
	buffer_load_b128 v[224:227], v237, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v238, s[24:27], s44 offen
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18496
	ds_load_b128 v[196:199], v233 offset:18512
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20800
	ds_load_b128 v[204:207], v233 offset:20816
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23104
	ds_load_b128 v[212:215], v233 offset:23120
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25408
	ds_load_b128 v[220:223], v233 offset:25424
	s_clause 0x7
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:224
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:240
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:224
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:240
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:224
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:240
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:224
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:240
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227] offset:9216
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:13824
	s_add_u32 s44, s44, s45
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18528
	ds_load_b128 v[196:199], v233 offset:18544
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20832
	ds_load_b128 v[204:207], v233 offset:20848
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23136
	ds_load_b128 v[212:215], v233 offset:23152
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25440
	ds_load_b128 v[220:223], v233 offset:25456
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:256
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:272
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:256
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:272
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:256
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:272
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:256
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:272
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_waitcnt lgkmcnt(4)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_barrier
	s_add_u32 s40, s40, 256
	s_add_u32 s41, s41, 256
	s_add_u32 s42, s42, 256
	s_add_u32 s43, s43, 256
	s_sub_u32 s48, s48, 1
	s_cmp_lg_u32 s48, 0
	s_cbranch_scc1 .Lpair
	s_clause 0x7
	ds_load_b128 v[192:195], v233
	ds_load_b128 v[196:199], v233 offset:16
	ds_load_b128 v[200:203], v233 offset:2304
	ds_load_b128 v[204:207], v233 offset:2320
	ds_load_b128 v[208:211], v233 offset:4608
	ds_load_b128 v[212:215], v233 offset:4624
	ds_load_b128 v[216:219], v233 offset:6912
	ds_load_b128 v[220:223], v233 offset:6928
	s_clause 0x9
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:32
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:48
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:32
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:48
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:32
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:48
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:32
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:48
	buffer_load_b128 v[224:227], v235, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v236, s[24:27], s44 offen
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(16)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:32
	ds_load_b128 v[196:199], v233 offset:48
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2336
	ds_load_b128 v[204:207], v233 offset:2352
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4640
	ds_load_b128 v[212:215], v233 offset:4656
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:6944
	ds_load_b128 v[220:223], v233 offset:6960
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:64
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:80
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:64
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:80
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:64
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:80
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:64
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:80
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227] offset:18432
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:23040
	s_clause 0x1
	buffer_load_b128 v[224:227], v237, s[24:27], s44 offen
	buffer_load_b128 v[228:231], v238, s[24:27], s44 offen
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:64
	ds_load_b128 v[196:199], v233 offset:80
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2368
	ds_load_b128 v[204:207], v233 offset:2384
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4672
	ds_load_b128 v[212:215], v233 offset:4688
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:6976
	ds_load_b128 v[220:223], v233 offset:6992
	s_clause 0x7
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:96
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:112
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:96
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:112
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:96
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:112
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:96
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:112
	s_waitcnt vmcnt(9)
	ds_store_b128 v234, v[224:227] offset:27648
	s_waitcnt vmcnt(8)
	ds_store_b128 v234, v[228:231] offset:32256
	s_add_u32 s44, s44, s45
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:96
	ds_load_b128 v[196:199], v233 offset:112
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:2400
	ds_load_b128 v[204:207], v233 offset:2416
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:4704
	ds_load_b128 v[212:215], v233 offset:4720
	s_waitcnt lgkmcnt(8)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:7008
	ds_load_b128 v[220:223], v233 offset:7024
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:128
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:144
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:128
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:144
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:128
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:144
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:128
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:144
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_waitcnt lgkmcnt(4)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_barrier
	s_clause 0x7
	ds_load_b128 v[192:195], v233 offset:18432
	ds_load_b128 v[196:199], v233 offset:18448
	ds_load_b128 v[200:203], v233 offset:20736
	ds_load_b128 v[204:207], v233 offset:20752
	ds_load_b128 v[208:211], v233 offset:23040
	ds_load_b128 v[212:215], v233 offset:23056
	ds_load_b128 v[216:219], v233 offset:25344
	ds_load_b128 v[220:223], v233 offset:25360
	s_clause 0x7
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:160
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:176
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:160
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:176
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:160
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:176
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:160
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:176
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18464
	ds_load_b128 v[196:199], v233 offset:18480
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20768
	ds_load_b128 v[204:207], v233 offset:20784
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23072
	ds_load_b128 v[212:215], v233 offset:23088
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25376
	ds_load_b128 v[220:223], v233 offset:25392
	s_clause 0x7
	buffer_load_b128 v[128:131], v232, s[28:31], s40 offen offset:192
	buffer_load_b128 v[132:135], v232, s[28:31], s40 offen offset:208
	buffer_load_b128 v[136:139], v232, s[28:31], s41 offen offset:192
	buffer_load_b128 v[140:143], v232, s[28:31], s41 offen offset:208
	buffer_load_b128 v[144:147], v232, s[28:31], s42 offen offset:192
	buffer_load_b128 v[148:151], v232, s[28:31], s42 offen offset:208
	buffer_load_b128 v[152:155], v232, s[28:31], s43 offen offset:192
	buffer_load_b128 v[156:159], v232, s[28:31], s43 offen offset:208
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18496
	ds_load_b128 v[196:199], v233 offset:18512
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20800
	ds_load_b128 v[204:207], v233 offset:20816
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23104
	ds_load_b128 v[212:215], v233 offset:23120
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25408
	ds_load_b128 v[220:223], v233 offset:25424
	s_clause 0x7
	buffer_load_b128 v[160:163], v232, s[28:31], s40 offen offset:224
	buffer_load_b128 v[164:167], v232, s[28:31], s40 offen offset:240
	buffer_load_b128 v[168:171], v232, s[28:31], s41 offen offset:224
	buffer_load_b128 v[172:175], v232, s[28:31], s41 offen offset:240
	buffer_load_b128 v[176:179], v232, s[28:31], s42 offen offset:224
	buffer_load_b128 v[180:183], v232, s[28:31], s42 offen offset:240
	buffer_load_b128 v[184:187], v232, s[28:31], s43 offen offset:224
	buffer_load_b128 v[188:191], v232, s[28:31], s43 offen offset:240
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(14)
	v_wmma_f32_16x16x16_f16 v[0:7], v[128:135], v[192:199], v[0:7]
	s_waitcnt vmcnt(12)
	v_wmma_f32_16x16x16_f16 v[32:39], v[136:143], v[192:199], v[32:39]
	s_waitcnt vmcnt(10)
	v_wmma_f32_16x16x16_f16 v[64:71], v[144:151], v[192:199], v[64:71]
	s_waitcnt vmcnt(8)
	v_wmma_f32_16x16x16_f16 v[96:103], v[152:159], v[192:199], v[96:103]
	s_clause 0x1
	ds_load_b128 v[192:195], v233 offset:18528
	ds_load_b128 v[196:199], v233 offset:18544
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[8:15], v[128:135], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[136:143], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[144:151], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[152:159], v[200:207], v[104:111]
	s_clause 0x1
	ds_load_b128 v[200:203], v233 offset:20832
	ds_load_b128 v[204:207], v233 offset:20848
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[16:23], v[128:135], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[136:143], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[144:151], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[152:159], v[208:215], v[112:119]
	s_clause 0x1
	ds_load_b128 v[208:211], v233 offset:23136
	ds_load_b128 v[212:215], v233 offset:23152
	s_waitcnt lgkmcnt(6)
	v_wmma_f32_16x16x16_f16 v[24:31], v[128:135], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[136:143], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[144:151], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[152:159], v[216:223], v[120:127]
	s_clause 0x1
	ds_load_b128 v[216:219], v233 offset:25440
	ds_load_b128 v[220:223], v233 offset:25456
	s_waitcnt lgkmcnt(6)
	s_waitcnt vmcnt(6)
	v_wmma_f32_16x16x16_f16 v[0:7], v[160:167], v[192:199], v[0:7]
	s_waitcnt vmcnt(4)
	v_wmma_f32_16x16x16_f16 v[32:39], v[168:175], v[192:199], v[32:39]
	s_waitcnt vmcnt(2)
	v_wmma_f32_16x16x16_f16 v[64:71], v[176:183], v[192:199], v[64:71]
	s_waitcnt vmcnt(0)
	v_wmma_f32_16x16x16_f16 v[96:103], v[184:191], v[192:199], v[96:103]
	s_waitcnt lgkmcnt(4)
	v_wmma_f32_16x16x16_f16 v[8:15], v[160:167], v[200:207], v[8:15]
	v_wmma_f32_16x16x16_f16 v[40:47], v[168:175], v[200:207], v[40:47]
	v_wmma_f32_16x16x16_f16 v[72:79], v[176:183], v[200:207], v[72:79]
	v_wmma_f32_16x16x16_f16 v[104:111], v[184:191], v[200:207], v[104:111]
	s_waitcnt lgkmcnt(2)
	v_wmma_f32_16x16x16_f16 v[16:23], v[160:167], v[208:215], v[16:23]
	v_wmma_f32_16x16x16_f16 v[48:55], v[168:175], v[208:215], v[48:55]
	v_wmma_f32_16x16x16_f16 v[80:87], v[176:183], v[208:215], v[80:87]
	v_wmma_f32_16x16x16_f16 v[112:119], v[184:191], v[208:215], v[112:119]
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[24:31], v[160:167], v[216:223], v[24:31]
	v_wmma_f32_16x16x16_f16 v[56:63], v[168:175], v[216:223], v[56:63]
	v_wmma_f32_16x16x16_f16 v[88:95], v[176:183], v[216:223], v[88:95]
	v_wmma_f32_16x16x16_f16 v[120:127], v[184:191], v[216:223], v[120:127]
	v_mbcnt_lo_u32_b32 v128, -1, 0
	v_lshrrev_b32_e32 v129, 4, v128
	v_and_b32_e32 v130, 15, v128
	s_cmp_lt_u32 s37, 64
	s_cbranch_scc1 .Ledge
	s_sub_u32 s52, s37, 64
	s_cmp_gt_u32 s46, s52
	s_cbranch_scc1 .Ledge
	s_cmp_lt_u32 s2, 64
	s_cbranch_scc1 .Ledge
	s_sub_u32 s52, s2, 64
	s_cmp_gt_u32 s47, s52
	s_cbranch_scc1 .Ledge
	s_mul_i32 s49, s46, s7
	s_add_u32 s49, s49, s6
	s_add_u32 s49, s49, s8
	s_add_u32 s49, s49, s47
	s_lshl_b32 s49, s49, 2
	s_lshl_b32 s50, s7, 3
	v_mul_u32_u24_e32 v131, s7, v129
	v_add_lshl_u32 v131, v131, v130, 2
	s_clause 0x3
	buffer_store_b32 v0, v131, s[32:35], s49 offen
	buffer_store_b32 v8, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v16, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v24, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v1, v131, s[32:35], s49 offen
	buffer_store_b32 v9, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v17, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v25, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v2, v131, s[32:35], s49 offen
	buffer_store_b32 v10, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v18, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v26, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v3, v131, s[32:35], s49 offen
	buffer_store_b32 v11, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v19, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v27, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v4, v131, s[32:35], s49 offen
	buffer_store_b32 v12, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v20, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v28, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v5, v131, s[32:35], s49 offen
	buffer_store_b32 v13, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v21, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v29, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v6, v131, s[32:35], s49 offen
	buffer_store_b32 v14, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v22, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v30, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v7, v131, s[32:35], s49 offen
	buffer_store_b32 v15, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v23, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v31, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v32, v131, s[32:35], s49 offen
	buffer_store_b32 v40, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v48, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v56, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v33, v131, s[32:35], s49 offen
	buffer_store_b32 v41, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v49, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v57, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v34, v131, s[32:35], s49 offen
	buffer_store_b32 v42, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v50, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v58, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v35, v131, s[32:35], s49 offen
	buffer_store_b32 v43, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v51, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v59, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v36, v131, s[32:35], s49 offen
	buffer_store_b32 v44, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v52, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v60, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v37, v131, s[32:35], s49 offen
	buffer_store_b32 v45, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v53, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v61, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v38, v131, s[32:35], s49 offen
	buffer_store_b32 v46, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v54, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v62, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v39, v131, s[32:35], s49 offen
	buffer_store_b32 v47, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v55, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v63, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v64, v131, s[32:35], s49 offen
	buffer_store_b32 v72, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v80, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v88, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v65, v131, s[32:35], s49 offen
	buffer_store_b32 v73, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v81, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v89, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v66, v131, s[32:35], s49 offen
	buffer_store_b32 v74, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v82, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v90, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v67, v131, s[32:35], s49 offen
	buffer_store_b32 v75, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v83, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v91, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v68, v131, s[32:35], s49 offen
	buffer_store_b32 v76, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v84, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v92, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v69, v131, s[32:35], s49 offen
	buffer_store_b32 v77, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v85, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v93, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v70, v131, s[32:35], s49 offen
	buffer_store_b32 v78, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v86, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v94, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v71, v131, s[32:35], s49 offen
	buffer_store_b32 v79, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v87, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v95, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v96, v131, s[32:35], s49 offen
	buffer_store_b32 v104, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v112, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v120, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v97, v131, s[32:35], s49 offen
	buffer_store_b32 v105, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v113, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v121, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v98, v131, s[32:35], s49 offen
	buffer_store_b32 v106, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v114, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v122, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v99, v131, s[32:35], s49 offen
	buffer_store_b32 v107, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v115, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v123, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v100, v131, s[32:35], s49 offen
	buffer_store_b32 v108, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v116, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v124, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v101, v131, s[32:35], s49 offen
	buffer_store_b32 v109, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v117, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v125, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v102, v131, s[32:35], s49 offen
	buffer_store_b32 v110, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v118, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v126, v131, s[32:35], s49 offen offset:192
	s_add_u32 s49, s49, s50
	s_clause 0x3
	buffer_store_b32 v103, v131, s[32:35], s49 offen
	buffer_store_b32 v111, v131, s[32:35], s49 offen offset:64
	buffer_store_b32 v119, v131, s[32:35], s49 offen offset:128
	buffer_store_b32 v127, v131, s[32:35], s49 offen offset:192
	s_branch .Lend
.Ledge:
	s_add_u32 s49, s6, s8
	s_lshl_b32 s49, s49, 2
	s_sub_u32 s52, s37, 1
	s_sub_u32 s53, s2, 1
	s_add_u32 s54, s47, 0
	v_add_nc_u32_e32 v136, s54, v130
	v_min_u32_e32 v140, s53, v136
	s_add_u32 s54, s47, 16
	v_add_nc_u32_e32 v137, s54, v130
	v_min_u32_e32 v141, s53, v137
	s_add_u32 s54, s47, 32
	v_add_nc_u32_e32 v138, s54, v130
	v_min_u32_e32 v142, s53, v138
	s_add_u32 s54, s47, 48
	v_add_nc_u32_e32 v139, s54, v130
	v_min_u32_e32 v143, s53, v139
	s_add_u32 s54, s46, 0
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v0, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v8, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v16, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v24, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 2
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v1, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v9, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v17, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v25, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 4
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v2, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v10, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v18, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v26, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 6
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v3, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v11, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v19, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v27, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 8
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v4, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v12, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v20, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v28, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 10
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v5, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v13, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v21, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v29, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 12
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v6, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v14, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v22, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v30, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 14
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v7, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v15, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v23, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v31, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 16
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v32, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v40, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v48, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v56, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 18
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v33, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v41, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v49, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v57, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 20
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v34, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v42, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v50, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v58, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 22
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v35, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v43, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v51, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v59, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 24
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v36, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v44, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v52, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v60, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 26
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v37, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v45, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v53, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v61, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 28
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v38, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v46, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v54, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v62, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 30
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v39, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v47, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v55, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v63, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 32
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v64, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v72, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v80, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v88, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 34
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v65, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v73, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v81, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v89, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 36
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v66, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v74, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v82, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v90, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 38
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v67, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v75, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v83, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v91, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 40
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v68, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v76, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v84, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v92, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 42
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v69, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v77, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v85, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v93, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 44
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v70, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v78, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v86, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v94, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 46
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v71, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v79, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v87, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v95, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 48
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v96, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v104, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v112, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v120, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 50
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v97, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v105, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v113, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v121, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 52
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v98, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v106, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v114, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v122, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 54
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v99, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v107, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v115, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v123, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 56
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v100, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v108, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v116, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v124, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 58
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v101, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v109, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v117, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v125, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 60
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v102, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v110, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v118, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v126, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	s_add_u32 s54, s46, 62
	v_add_nc_u32_e32 v132, s54, v129
	v_min_u32_e32 v133, s52, v132
	v_mul_u32_u24_e32 v134, s7, v133
	v_add_lshl_u32 v135, v134, v140, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v136
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v103, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v141, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v137
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v111, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v142, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v138
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v119, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
	v_add_lshl_u32 v135, v134, v143, 2
	v_cmpx_gt_u32_e32 s37, v132
	s_waitcnt_depctr 0xfff
	v_cmpx_gt_u32_e32 s2, v139
	s_waitcnt_depctr 0xfff
	buffer_store_b32 v127, v135, s[32:35], s49 offen
	s_mov_b32 exec_lo, -1
	s_waitcnt_depctr 0xfff
.Lend:
	s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
	s_endpgm
