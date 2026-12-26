# Tests of the check of the IOps that the executors of FlashAttentionMmaDPP and FlashAttentionDPP make
# (include/fused_kernel/algorithms/attention/flash_attention_mma.h and flash_attention.h), made as the ones of
# utest_stencil_dpp_check. CUDA only (the DPPs are ParArch::GPU_NVIDIA).
#
# utest_flash_attention_check.h is discovered like any other test (the correct executions, utest_flash_attention_check_cu).
# This file adds the compile-fail tests: for each of the wrong executions there is a target built from the same header
# with -DFKL_ATTENTION_CHECK_WRONG=<execution>, which is NOT part of "all", and a ctest test that builds only that target
# through check_rejected.cmake of utest_chain_check. The test passes only if the build fails, its output has the message
# of the check and it has no other error. As in utest_stencil_dpp_check, the correct variant also executes wrong IOps
# whose report says nothing (AttentionCheckNotAnIOp), which compiles only if the executors instantiate nothing else with
# them. The tests share the resource lock of the ones of utest_chain_check, because they all run the build tool on the
# same build directory.

set(ATTENTION_CHECK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/utest_flash_attention_check.h")
set(ATTENTION_CHECK_REJECTED "${CMAKE_SOURCE_DIR}/utests/core/execution_model/utest_chain_check/check_rejected.cmake")
set(ATTENTION_CHECK_MESSAGE_1 "FlashAttentionMmaDPP: Q_STAGING is COPY or REGISTERS")
set(ATTENTION_CHECK_MESSAGE_2 "FlashAttentionMmaDPP needs its stages as a Tuple")
set(ATTENTION_CHECK_MESSAGE_3 "FlashAttentionMmaDPP needs its products as a Tuple")
set(ATTENTION_CHECK_MESSAGE_4 "FlashAttentionMmaDPP needs its softmax as a Tuple of 14 IOps")
set(ATTENTION_CHECK_MESSAGE_5 "FlashAttentionMmaDPP needs a complete Read or ReadBack IOp for Q, K and V")
set(ATTENTION_CHECK_MESSAGE_6 "FlashAttentionMmaDPP: a COPY staging copies the bytes of a PerThreadRead")
set(ATTENTION_CHECK_MESSAGE_7 "FlashAttentionMmaDPP: the stage of an operand does not fit its staging")
set(ATTENTION_CHECK_MESSAGE_8 "FlashAttentionMmaDPP: a product IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_9 "FlashAttentionMmaDPP: the INIT IOp must take NullType")
set(ATTENTION_CHECK_MESSAGE_10 "FlashAttentionMmaDPP: the SCORE IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_11 "FlashAttentionMmaDPP: a softmax step IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_12 "FlashAttentionMmaDPP needs a Write IOp of float2")
set(ATTENTION_CHECK_MESSAGE_13 "FlashAttentionDPP needs its products as a Tuple")
set(ATTENTION_CHECK_MESSAGE_14 "FlashAttentionDPP needs its softmax as a Tuple of 9 IOps")
set(ATTENTION_CHECK_MESSAGE_15 "FlashAttentionDPP needs complete Read or ReadBack IOps that give float")
set(ATTENTION_CHECK_MESSAGE_16 "FlashAttentionDPP: a product IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_17 "FlashAttentionDPP: the INIT IOp must take NullType")
set(ATTENTION_CHECK_MESSAGE_18 "FlashAttentionDPP: the SCORE IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_19 "FlashAttentionDPP: a softmax step IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_20 "FlashAttentionDPP needs a Write IOp of float for the output")
set(ATTENTION_CHECK_MESSAGE_21 "FlashAttentionMmaDPP: the SCORE IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_22 "FlashAttentionMmaDPP without IOp types chooses its tiles")
set(ATTENTION_CHECK_MESSAGE_23 "FlashAttentionMmaDPP: a product operation must declare the k of its fragments")
set(ATTENTION_CHECK_MESSAGE_24 "FlashAttentionMmaDPP: the QK\\^T product and the P V product must have the same DEPTH")
set(ATTENTION_CHECK_MESSAGE_25 "FlashAttentionMmaDPP: a COPY staging copies the bytes of a PerThreadRead")
set(ATTENTION_CHECK_MESSAGE_26 "FlashAttentionMmaDPP: a COPY staging copies the bytes of a PerThreadRead")
set(ATTENTION_CHECK_MESSAGE_27 "FlashAttentionMmaDPP: with products of DEPTH 32, Q_STAGING and KV_STAGING are COPY")
set(ATTENTION_CHECK_MESSAGE_28 "FlashAttentionMmaDPP: a softmax step IOp must take Tuple")
set(ATTENTION_CHECK_MESSAGE_29 "HEAD_DIM must be a multiple of 64 with products of DEPTH 32")
set(ATTENTION_CHECK_MESSAGE_30 "FlashAttentionMmaSplitKVDPP has no products of DEPTH 32")
set(ATTENTION_CHECK_MESSAGE_31 "MmaM16N8K32E4m3 needs sm_89 or newer")
set(ATTENTION_CHECK_MESSAGE_32 "FlashAttentionMmaDPP: the TokenValue of a stage must be trivially copyable")
set(ATTENTION_CHECK_MESSAGE_33 "FlashAttentionMmaDPP: the TokenValue of a stage must be trivially copyable")
set(ATTENTION_CHECK_MESSAGE_34 "FlashAttentionMmaDPP: a stage with a TokenValue must have tokenValueAt")
set(ATTENTION_CHECK_MESSAGE_35 "FlashAttentionMmaDPP: a stage with a TokenValue must have tokenValueAt")
set(ATTENTION_CHECK_WRONG_EXECUTIONS 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35)
# The executions with FP8 products are compiled for sm_89, whatever the build is for (they never run): for an older GPU they
# would have the error of 31 as well. 31 is compiled for sm_87 to get it.
set(ATTENTION_CHECK_FP8_EXECUTIONS 24 25 26 27 28 29 30)

# An executable built from utest_flash_attention_check.h for CUDA, with the compile definitions DEFINITIONS, not part of
# "all" and without a test that runs it
function(add_attention_check_target TARGET_NAME_EXT DEFINITIONS)
    set(TEST_GENERATED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME_EXT}/launcher.cu")
    set(TEST_SOURCE "${ATTENTION_CHECK_SOURCE}")
    configure_file(${CMAKE_SOURCE_DIR}/tests/launcher.in ${TEST_GENERATED_SOURCE} @ONLY)
    add_executable(${TARGET_NAME_EXT} EXCLUDE_FROM_ALL "${TEST_GENERATED_SOURCE};${ATTENTION_CHECK_SOURCE}")
    configure_test_target_flags("${TARGET_NAME_EXT}" "${ATTENTION_CHECK_SOURCE}" "")
    target_sources(${TARGET_NAME_EXT} PRIVATE ${LAUNCH_SOURCES})
    target_compile_definitions(${TARGET_NAME_EXT} PRIVATE ${DEFINITIONS})
    add_cuda_to_test(${TARGET_NAME_EXT})
    set_ide_target_folder(${TARGET_NAME_EXT} "/utests/algorithm/attention" cu)
endfunction()

if (CMAKE_CUDA_COMPILER AND ENABLE_CUDA)
    foreach(EXECUTION ${ATTENTION_CHECK_WRONG_EXECUTIONS})
        set(TARGET_NAME_EXT "utest_flash_attention_check_wrong${EXECUTION}_cu")
        add_attention_check_target("${TARGET_NAME_EXT}" "FKL_ATTENTION_CHECK_WRONG=${EXECUTION}")
        if (EXECUTION IN_LIST ATTENTION_CHECK_FP8_EXECUTIONS)
            set_target_properties(${TARGET_NAME_EXT} PROPERTIES CUDA_ARCHITECTURES 89)
        elseif (EXECUTION EQUAL 31)
            set_target_properties(${TARGET_NAME_EXT} PROPERTIES CUDA_ARCHITECTURES 87)
        endif()
        add_test(NAME ${TARGET_NAME_EXT}_rejected
                 COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${TARGET_NAME_EXT}
                         -DCONFIG=$<CONFIG> "-DMESSAGE=${ATTENTION_CHECK_MESSAGE_${EXECUTION}}"
                         -P ${ATTENTION_CHECK_REJECTED})
        set_tests_properties(${TARGET_NAME_EXT}_rejected PROPERTIES RESOURCE_LOCK fkl_chain_check_build)
    endforeach()
endif()
