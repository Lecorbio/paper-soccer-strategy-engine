# Relay reserves its own search tree on construction. Keep that cost out of
# the normal game and review modules and load this one only in a worker.
if(EMSCRIPTEN)
  function(papersoccer_relay_module target name)
    add_executable(${target} src/web/relay_wasm_bridge.cpp)
    target_compile_options(${target} PRIVATE -O3 -flto -msimd128)
    target_link_options(${target} PRIVATE
      --no-entry -O3 -flto -msimd128
      -sMODULARIZE=1
      -sEXPORT_NAME=createPaperSoccerRelayModule
      -sEXPORT_ES6=0
      -sSINGLE_FILE=1
      -sSINGLE_FILE_BINARY_ENCODE=0
      -sENVIRONMENT=worker,node
      -sFILESYSTEM=0
      # The original tree, path buffer and cache reserve about 65.4 MiB.
      # Allow room for the model, recursive trails and allocator overhead.
      -sSTACK_SIZE=1048576
      -sINITIAL_MEMORY=83886080
      -sALLOW_MEMORY_GROWTH=1
      # Some browsers reject TextDecoder.decode() on a resizable buffer.
      # Retain Wasm growth with ordinary JS views refreshed after growth.
      -sGROWABLE_ARRAYBUFFERS=0
      -sMAXIMUM_MEMORY=201326592
      -sABORTING_MALLOC=1
      "-sEXPORTED_RUNTIME_METHODS=['ccall']"
    )
    set_target_properties(${target} PROPERTIES
      OUTPUT_NAME ${name} SUFFIX .js
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/web)
  endfunction()

  papersoccer_relay_module(papersoccer_relay_wasm papersoccer-relay-wasm)
  set(relay_release "${CMAKE_CURRENT_SOURCE_DIR}/web/papersoccer-relay-wasm.js")
  add_custom_target(update_papersoccer_relay_wasm
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:papersoccer_relay_wasm> ${relay_release}
    DEPENDS papersoccer_relay_wasm)
  add_custom_target(check_papersoccer_relay_wasm
    COMMAND ${CMAKE_COMMAND} -E compare_files
            $<TARGET_FILE:papersoccer_relay_wasm> ${relay_release}
    DEPENDS papersoccer_relay_wasm)
  add_test(NAME papersoccer_relay_wasm_artifact_current
    COMMAND ${CMAKE_COMMAND} -E compare_files
            $<TARGET_FILE:papersoccer_relay_wasm> ${relay_release})

  papersoccer_relay_module(papersoccer_relay_parity_wasm papersoccer-relay-parity)
  target_compile_definitions(papersoccer_relay_parity_wasm PRIVATE PAPERSOCCER_RELAY_PARITY)
  add_dependencies(check_papersoccer_relay_wasm papersoccer_relay_parity_wasm)
  if(PAPERSOCCER_NODE_EXECUTABLE)
    add_test(NAME papersoccer_relay_wasm_parity
      COMMAND ${CMAKE_COMMAND} -E env
        PAPERSOCCER_RELAY_PARITY_MODULE=$<TARGET_FILE:papersoccer_relay_parity_wasm>
        ${PAPERSOCCER_NODE_EXECUTABLE} --test
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/web/web_relay_wasm_test.mjs)
  endif()
endif()
