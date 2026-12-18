# Copyright (c) 2020 Adithya Venkatarao
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to
# the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#

cmake_minimum_required(VERSION 3.10)

project(src)
set(COMMON_FILES
    # Header Files
    common/config.h
    common/logger.h
    common/numeric.h
    common/strings.h
    common/timer.h
    # Source Files
    common/logger.cpp
    common/strings.cpp
    common/timer.cpp
)

set(CORE_FILES
    # Header Files
    core/debug_util.h
    core/render_pass_builder.h
    core/vulkan_common.h
    core/vulkan_formats.h
    core/vulkan_helpers.h
    core/vulkan_strings.h
    core/device.h
    core/instance.h
    core/physical_device.h
    core/queue.h
    core/swapchain.h
    core/image_view.h
    core/image.h
    core/render_pass.h
    core/pipeline.h
    core/pipeline_layout.h
    core/framebuffer.h
    core/command_pool.h
    core/command_buffer.h
    core/buffer.h
    core/descriptor_set_layout.h
    core/descriptor_pool.h
    core/descriptor_set.h
    core/sampler.h
    core/fence_pool.h
    core/semaphore_pool.h
    # Source Files
    core/debug_util.cpp
    core/render_pass_builder.cpp
    core/vulkan_common.cpp
    core/vulkan_formats.cpp
    core/vulkan_strings.cpp
    core/device.cpp
    core/instance.cpp
    core/physical_device.cpp
    core/queue.cpp
    core/swapchain.cpp
    core/image_view.cpp
    core/image.cpp
    core/render_pass.cpp
    core/pipeline.cpp
    core/pipeline_layout.cpp
    core/framebuffer.cpp
    core/command_pool.cpp
    core/command_buffer.cpp
    core/buffer.cpp
    core/descriptor_set_layout.cpp
    core/descriptor_pool.cpp
    core/descriptor_set.cpp
    core/sampler.cpp
    core/fence_pool.cpp
    core/semaphore_pool.cpp
)

set(PLATFORM_FILES
    # Header Files
    platform/input_event.h
    platform/window.h
    platform/platform.h
    platform/application.h
    # Source Files
    platform/input_event.cpp
    platform/window.cpp
    platform/platform.cpp
    platform/application.cpp
)

set(RENDERING_FILES
    # Header Files
    rendering/subpass.h
    rendering/shader_module.h
    rendering/pipeline_state.h
    rendering/graphics_pipeline_builder.h
    rendering/frustum.h
    rendering/ray_tracing_helpers.h
    rendering/camera.h
    rendering/camera_controller.h
    rendering/gltf_loader.h
    rendering/gltf_utils.h
    rendering/obj_loader.h
    rendering/slang_shader_compiler.h
    # Source Files
    rendering/subpass.cpp
    rendering/shader_module.cpp
    rendering/pipeline_state.cpp
    rendering/graphics_pipeline_builder.cpp
    rendering/frustum.cpp
    rendering/ray_tracing_helpers.cpp
    rendering/camera.cpp
    rendering/camera_controller.cpp
    rendering/gltf_loader.cpp
    rendering/gltf_utils.cpp
    rendering/obj_loader.cpp
    rendering/slang_shader_compiler.cpp
)

source_group("common\\" FILES ${COMMON_FILES})
source_group("core\\" FILES ${CORE_FILES})
source_group("platform\\" FILES ${PLATFORM_FILES})
source_group("rendering\\" FILES ${RENDERING_FILES})

set(PROJECT_FILES
    ${PLATFORM_FILES}
    ${COMMON_FILES}
    ${CORE_FILES}
    ${RENDERING_FILES}
)

add_library(${PROJECT_NAME} STATIC ${PROJECT_FILES})

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Link third party libraries
target_link_libraries(${PROJECT_NAME}
    volk
    glm
    spdlog
    imgui
    VulkanMemoryAllocator
    stb
    tinyobjloader
    tinygltf
    basis_universal
    slang
)

# Link platform specific libraries
if(ANDROID)
    target_link_libraries(${PROJECT_NAME} log android native_app_glue)
else()
    if (NOT DIRECT_TO_DISPLAY)
        target_link_libraries(${PROJECT_NAME} glfw)
    endif()
endif()