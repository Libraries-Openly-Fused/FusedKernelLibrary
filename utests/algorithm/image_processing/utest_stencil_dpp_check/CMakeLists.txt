# Tests of the check of the IOps that the executors of StencilDPP make
# (include/fused_kernel/algorithms/image_processing/stencil.h), made as the ones of utest_reduce_dpp_check.
#
# utest_stencil_dpp_check.h is discovered like any other test (the correct executions, on the target of every enabled
# backend: utest_stencil_dpp_check_cpp, _cu, _hip). This file adds:
#  - the same test with the executor of ParArch::CPU_MULTITHREAD (utest_stencil_dpp_check_cpu_mt_cpp), when it is
#    enabled
#  - the compile-fail tests. For each of the wrong executions and each backend there is a target built from the same
#    header with -DFKL_STENCIL_CHECK_WRONG=<execution>, which is NOT part of "all", and a ctest test that builds only
#    that target through check_rejected.cmake of utest_chain_check. The test passes only if the build fails, its output
#    has the message of the check and it has no other error. As in utest_reduce_dpp_check, the correct variant also
#    executes wrong IOps whose report says nothing (StencilCheckNotAnIOp), which compiles only if the executor
#    instantiates nothing else with them. The tests share the resource lock of the ones of utest_chain_check, because
#    they all run the build tool on the same build directory.

set(STENCIL_CHECK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/utest_stencil_dpp_check.h")
set(STENCIL_CHECK_REJECTED "${CMAKE_SOURCE_DIR}/utests/core/execution_model/utest_chain_check/check_rejected.cmake")
set(STENCIL_CHECK_MESSAGE_1 "StencilDPP needs compute IOps")
set(STENCIL_CHECK_MESSAGE_2 "StencilDPP: what the window gives")
set(STENCIL_CHECK_MESSAGE_3 "StencilDPP: an AccumulationIOp must take a Tuple of two values of its OutputType")
set(STENCIL_CHECK_MESSAGE_4 "StencilDPP: the OutputType of a FirstIOp must be the accumulator type")
set(STENCIL_CHECK_MESSAGE_5 "StencilDPP: the accumulator type, the OutputType of an AccumulationIOp, is not convertible")
set(STENCIL_CHECK_MESSAGE_6 "StencilDPP: the OutputType of the FinalIOp of every pass but the last")
set(STENCIL_CHECK_MESSAGE_7 "StencilDPP: the OutputType of the FinalIOp of the last pass is not convertible")
set(STENCIL_CHECK_MESSAGE_8 "StencilDPP: the accumulator type, the OutputType of an AccumulationIOp, must be copy")
set(STENCIL_CHECK_MESSAGE_9 "StencilDPP needs a complete Read or ReadBack IOp to read the images")
set(STENCIL_CHECK_MESSAGE_10 "StencilDPP needs a complete Read or ReadBack IOp to read the weights")
set(STENCIL_CHECK_MESSAGE_11 "StencilDPP needs a Write IOp to write the results with")
set(STENCIL_CHECK_MESSAGE_12 "StencilDPP needs its passes as a Tuple of one or more Tuple")
set(STENCIL_CHECK_MESSAGE_13 "StencilDPP runs 1 to 4 passes")
set(STENCIL_CHECK_MESSAGE_14 "StencilDPP with StencilWeights::NONE has no weight read")
set(STENCIL_CHECK_MESSAGE_15 "StencilDPP with StencilWeights::READ needs a weight read")
set(STENCIL_CHECK_WRONG_EXECUTIONS 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)

# An executable built from utest_stencil_dpp_check.h for the backend of EXTENSION (cpp, cu or hip), with the compile
# definitions DEFINITIONS. With EXCLUDE it is not part of "all" and has no test that runs it.
function(add_stencil_check_target TARGET_NAME_EXT EXTENSION DEFINITIONS EXCLUDE)
    set(TEST_GENERATED_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME_EXT}/launcher.${EXTENSION}")
    set(TEST_SOURCE "${STENCIL_CHECK_SOURCE}")
    configure_file(${CMAKE_SOURCE_DIR}/tests/launcher.in ${TEST_GENERATED_SOURCE} @ONLY)
    if (EXCLUDE)
        add_executable(${TARGET_NAME_EXT} EXCLUDE_FROM_ALL "${TEST_GENERATED_SOURCE};${STENCIL_CHECK_SOURCE}")
    else()
        add_executable(${TARGET_NAME_EXT} "${TEST_GENERATED_SOURCE};${STENCIL_CHECK_SOURCE}")
    endif()
    configure_test_target_flags("${TARGET_NAME_EXT}" "${STENCIL_CHECK_SOURCE}" "")
    target_sources(${TARGET_NAME_EXT} PRIVATE ${LAUNCH_SOURCES})
    if (DEFINITIONS)
        target_compile_definitions(${TARGET_NAME_EXT} PRIVATE ${DEFINITIONS})
    endif()
    if (${EXTENSION} STREQUAL "cu")
        add_cuda_to_test(${TARGET_NAME_EXT})
    elseif (${EXTENSION} STREQUAL "hip")
        add_hip_to_test(${TARGET_NAME_EXT})
    endif()
    set_ide_target_folder(${TARGET_NAME_EXT} "/utests/algorithm/image_processing" ${EXTENSION})
    if (NOT EXCLUDE)
        add_test(NAME ${TARGET_NAME_EXT} COMMAND ${TARGET_NAME_EXT})
    endif()
endfunction()

# The wrong executions of one backend: a target each, and a test that passes if the build of the target fails with the
# message of the check and no other error. TAG names the backend in the targets (cpp, cpu_mt, cu, hip)
function(add_stencil_check_rejections TAG EXTENSION DEFINITIONS)
    foreach(EXECUTION ${STENCIL_CHECK_WRONG_EXECUTIONS})
        set(TARGET_NAME_EXT "utest_stencil_dpp_check_wrong${EXECUTION}_${TAG}")
        set(WRONG_DEFINITIONS ${DEFINITIONS} FKL_STENCIL_CHECK_WRONG=${EXECUTION})
        add_stencil_check_target("${TARGET_NAME_EXT}" "${EXTENSION}" "${WRONG_DEFINITIONS}" TRUE)
        add_test(NAME ${TARGET_NAME_EXT}_rejected
                 COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_BINARY_DIR} -DTARGET=${TARGET_NAME_EXT}
                         -DCONFIG=$<CONFIG> "-DMESSAGE=${STENCIL_CHECK_MESSAGE_${EXECUTION}}"
                         -P ${STENCIL_CHECK_REJECTED})
        set_tests_properties(${TARGET_NAME_EXT}_rejected PROPERTIES RESOURCE_LOCK fkl_chain_check_build)
    endforeach()
endfunction()

if (${ENABLE_CPU})
    add_stencil_check_rejections(cpp cpp "")
    if (${ENABLE_CPU_MULTITHREAD})
        add_stencil_check_target(utest_stencil_dpp_check_cpu_mt_cpp cpp "FKL_STENCIL_CHECK_CPU_MT" FALSE)
        add_stencil_check_rejections(cpu_mt cpp "FKL_STENCIL_CHECK_CPU_MT")
    endif()
endif()

if (CMAKE_CUDA_COMPILER AND ENABLE_CUDA)
    add_stencil_check_rejections(cu cu "")
endif()

if (CMAKE_HIP_COMPILER AND ENABLE_HIP)
    add_stencil_check_rejections(hip hip "")
endif()
