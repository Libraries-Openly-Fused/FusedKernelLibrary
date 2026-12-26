# The registers of the kernels of FlashAttentionMmaDPP with quantised K and V and HEAD_DIM 64, read from the binary, without
# a GPU: utest_flash_attention_quant_kv.h says why they must not need more than 168. CUDA only.
#
# utest_flash_attention_quant_kv.h is discovered like any other test (utest_flash_attention_quant_kv_cu, on the GPU). This
# file adds a target built from the same header with -DFKL_QUANT_KV_REGISTERS_ONLY, which holds only those kernels, compiled
# for sm_89 and sm_120 (nvcc 12: sm_89 only, see point 4 of the header) whatever the build is for. It is NOT part of "all":
# a ctest test builds it and reads it with cuobjdump (check_registers.cmake). It shares the resource lock of
# utest_chain_check, whose tests build in the same directory.

set(QUANT_KV_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/utest_flash_attention_quant_kv.h")

if (CMAKE_CUDA_COMPILER AND ENABLE_CUDA)
    get_filename_component(QUANT_KV_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    find_program(FKL_CUOBJDUMP cuobjdump HINTS "${QUANT_KV_CUDA_BIN}")
    if (FKL_CUOBJDUMP)
        set(TARGET_NAME_EXT "utest_flash_attention_quant_kv_registers_cu")
        set(TEST_GENERATED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME_EXT}/launcher.cu")
        set(TEST_SOURCE "${QUANT_KV_SOURCE}")
        configure_file(${CMAKE_SOURCE_DIR}/tests/launcher.in ${TEST_GENERATED_SOURCE} @ONLY)
        add_executable(${TARGET_NAME_EXT} EXCLUDE_FROM_ALL "${TEST_GENERATED_SOURCE};${QUANT_KV_SOURCE}")
        configure_test_target_flags("${TARGET_NAME_EXT}" "${QUANT_KV_SOURCE}" "")
        target_sources(${TARGET_NAME_EXT} PRIVATE ${LAUNCH_SOURCES})
        target_compile_definitions(${TARGET_NAME_EXT} PRIVATE FKL_QUANT_KV_REGISTERS_ONLY)
        add_cuda_to_test(${TARGET_NAME_EXT})
        set_ide_target_folder(${TARGET_NAME_EXT} "/utests/algorithm/attention" cu)
        if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
            set(QUANT_KV_ARCHITECTURES 89)
        else()
            set(QUANT_KV_ARCHITECTURES 89 120)
        endif()
        set_target_properties(${TARGET_NAME_EXT} PROPERTIES CUDA_ARCHITECTURES "${QUANT_KV_ARCHITECTURES}")
        list(JOIN QUANT_KV_ARCHITECTURES "," QUANT_KV_ARCHITECTURES_ARGUMENT)
        add_test(NAME ${TARGET_NAME_EXT}_read
                 COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${TARGET_NAME_EXT} -DCONFIG=$<CONFIG>
                         -DBINARY=$<TARGET_FILE:${TARGET_NAME_EXT}> -DCUOBJDUMP=${FKL_CUOBJDUMP}
                         -DARCHITECTURES=${QUANT_KV_ARCHITECTURES_ARGUMENT} -DKERNELS=2 -DMAX_REGISTERS=168
                         -P ${CMAKE_CURRENT_SOURCE_DIR}/check_registers.cmake)
        set_tests_properties(${TARGET_NAME_EXT}_read PROPERTIES RESOURCE_LOCK fkl_chain_check_build)
    else()
        message(STATUS "cuobjdump not found: no test of the registers of the attention with quantised K and V")
    endif()
endif()
