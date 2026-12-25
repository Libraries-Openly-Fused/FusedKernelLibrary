# Tests of the check of the IOps that the executor of FlashAttentionTmemDPP makes
# (include/fused_kernel/algorithms/attention/flash_attention_tmem.h), made as the ones of utest_flash_attention_check.
# CUDA only (the DPP is ParArch::GPU_NVIDIA).
#
# utest_flash_attention_tmem_check.h is discovered like any other test (the correct types and the arguments that throw).
# This file adds the compile-fail tests: for each of the wrong executions there is a target built from the same header with
# -DFKL_ATTENTION_TMEM_CHECK_WRONG=<execution>, which is NOT part of "all", and a ctest test that builds only that target
# through check_rejected.cmake of utest_chain_check. The test passes only if the build fails, its output has the message of
# the check and it has no other error.

set(TMEM_CHECK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/utest_flash_attention_tmem_check.h")
set(TMEM_CHECK_REJECTED "${CMAKE_SOURCE_DIR}/utests/core/execution_model/utest_chain_check/check_rejected.cmake")
set(TMEM_CHECK_MESSAGE_1 "FlashAttentionTmemDPP: HEAD_DIM is 64 or 128")
set(TMEM_CHECK_MESSAGE_2 "FlashAttentionTmemDPP: SCORE_COLUMNS is 32, 64 or 128")
set(TMEM_CHECK_MESSAGE_3 "FlashAttentionTmemDPP needs its stages as a Tuple")
set(TMEM_CHECK_MESSAGE_4 "FlashAttentionTmemDPP needs its products as a Tuple")
set(TMEM_CHECK_MESSAGE_5 "FlashAttentionTmemDPP needs its softmax as a Tuple of 14 IOps")
set(TMEM_CHECK_MESSAGE_6 "FlashAttentionTmemDPP: a product IOp must take TmemOperands")
set(TMEM_CHECK_MESSAGE_7 "FlashAttentionTmemDPP: a product operation must declare its k")
set(TMEM_CHECK_MESSAGE_8 "FlashAttentionTmemDPP: a product operation must name the machine of its addresses")
set(TMEM_CHECK_MESSAGE_9 "FlashAttentionTmemDPP: the machine of the products lacks one of thread")
set(TMEM_CHECK_MESSAGE_10 "FlashAttentionTmemDPP: the machine of the products lacks one of barrier")
set(TMEM_CHECK_MESSAGE_11 "FlashAttentionTmemDPP: the machine of the products lacks one of copy")
set(TMEM_CHECK_MESSAGE_12 "FlashAttentionTmemDPP: the machine of the products lacks one of allocate")
set(TMEM_CHECK_MESSAGE_13 "FlashAttentionTmemDPP: the machine of the products lacks one of load")
set(TMEM_CHECK_MESSAGE_14 "FlashAttentionTmemDPP: the machine of the products lacks one of startPhases")
set(TMEM_CHECK_MESSAGE_15 "FlashAttentionTmemDPP: the QK\\^T product and the P V product must have the same DEPTH")
set(TMEM_CHECK_MESSAGE_16 "FlashAttentionTmemDPP: the third product, the sum of the products of the tiles")
set(TMEM_CHECK_MESSAGE_17 "FlashAttentionTmemDPP copies the bytes of Q, K and V")
set(TMEM_CHECK_MESSAGE_18 "FlashAttentionTmemDPP has no stages")
set(TMEM_CHECK_MESSAGE_19 "FlashAttentionTmemDPP: the INIT IOp must take NullType")
set(TMEM_CHECK_MESSAGE_20 "FlashAttentionTmemDPP: the SCORE IOp must take Tuple")
set(TMEM_CHECK_MESSAGE_21 "FlashAttentionTmemDPP: a softmax step IOp must take Tuple")
set(TMEM_CHECK_MESSAGE_22 "FlashAttentionTmemDPP needs a Write IOp of float2")
set(TMEM_CHECK_MESSAGE_23 "MmaTmemE4m3 and MmaTmemBf16 need tcgen05")
set(TMEM_CHECK_MESSAGE_24 "FlashAttentionTmemDPP: TILE_KEYS is 64 or 128")
set(TMEM_CHECK_MESSAGE_25 "FlashAttentionTmemDPP: SCORE_COLUMNS is at most TILE_KEYS")
set(TMEM_CHECK_MESSAGE_26 "FlashAttentionTmemDPP: the INIT, PROBABILITY, PROBABILITY_EDGE, SUM, RESCALE, NORMALIZER and FINAL IOps")
set(TMEM_CHECK_MESSAGE_27 "FlashAttentionTmemDPP: the INIT, PROBABILITY, PROBABILITY_EDGE, SUM, RESCALE, NORMALIZER and FINAL IOps")

if (CMAKE_CUDA_COMPILER AND ENABLE_CUDA)
    foreach(EXECUTION RANGE 1 27)
        set(TARGET_NAME_EXT "utest_flash_attention_tmem_check_wrong${EXECUTION}_cu")
        set(TEST_GENERATED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME_EXT}/launcher.cu")
        set(TEST_SOURCE "${TMEM_CHECK_SOURCE}")
        configure_file(${CMAKE_SOURCE_DIR}/tests/launcher.in ${TEST_GENERATED_SOURCE} @ONLY)
        add_executable(${TARGET_NAME_EXT} EXCLUDE_FROM_ALL "${TEST_GENERATED_SOURCE};${TMEM_CHECK_SOURCE}")
        configure_test_target_flags("${TARGET_NAME_EXT}" "${TMEM_CHECK_SOURCE}" "")
        target_sources(${TARGET_NAME_EXT} PRIVATE ${LAUNCH_SOURCES})
        target_compile_definitions(${TARGET_NAME_EXT} PRIVATE "FKL_ATTENTION_TMEM_CHECK_WRONG=${EXECUTION}")
        add_cuda_to_test(${TARGET_NAME_EXT})
        set_ide_target_folder(${TARGET_NAME_EXT} "/utests/algorithm/attention" cu)
        if (EXECUTION EQUAL 23)
            set_target_properties(${TARGET_NAME_EXT} PROPERTIES CUDA_ARCHITECTURES 89)
        endif()
        add_test(NAME ${TARGET_NAME_EXT}_rejected
                 COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${TARGET_NAME_EXT}
                         -DCONFIG=$<CONFIG> "-DMESSAGE=${TMEM_CHECK_MESSAGE_${EXECUTION}}"
                         -P ${TMEM_CHECK_REJECTED})
        set_tests_properties(${TARGET_NAME_EXT}_rejected PROPERTIES RESOURCE_LOCK fkl_chain_check_build)
    endforeach()
endif()
