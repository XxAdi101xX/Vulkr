#version 460

#extension GL_GOOGLE_include_directive : enable
//#extension GL_EXT_debug_printf : enable

#include "../gpu_types.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;
layout(location = 3) in vec2 inTexCoord;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out int baseInstance;
layout(location = 4) out vec3 worldPos;
layout(location = 5) out vec3 viewDir;
layout(location = 6) out vec4 currentFramePosition;
layout(location = 7) out vec4 previousFramePosition;

layout(set = 0, binding = 0) uniform CurrentFrameCameraBuffer {
    mat4 view;
    mat4 proj;
} currentFrameCameraBuffer;

layout(std140, set = 1, binding = 0) readonly buffer CurrentFrameObjInstanceBuffer {
	ObjInstance objInstances[];
} currentFrameObjInstanceBuffer;

layout(set = 3, binding = 0) uniform PreviousFrameCameraBuffer {
    mat4 view;
    mat4 proj;
} previousFrameCameraBuffer;

layout(std140, set = 3, binding = 1) readonly buffer PreviousFrameObjInstanceBuffer {
	ObjInstance objInstances[];
} previousFrameObjInstanceBuffer;

layout(push_constant) uniform TaaPushConstant
{
    vec2 jitter;
    int frameSinceViewChange;
    int blank;
} pushConstant;

void main() {
    mat4 currentFrameModelMatrix = currentFrameObjInstanceBuffer.objInstances[gl_BaseInstance].transform;
    mat4 previousFrameModelMatrix = previousFrameObjInstanceBuffer.objInstances[gl_BaseInstance].transform;
    vec3 origin = vec3(inverse(currentFrameCameraBuffer.view) * vec4(0, 0, 0, 1));
    
    // Setting pixel shader inputs
    fragColor = inColor;
    fragNormal = inNormal;
    fragTexCoord = inTexCoord;
    baseInstance = gl_BaseInstance;
    worldPos = vec3(currentFrameModelMatrix * vec4(inPosition, 1.0));
    viewDir = vec3(worldPos - origin);

    vec4 currentClipPosUnjittered = currentFrameCameraBuffer.proj * currentFrameCameraBuffer.view * currentFrameModelMatrix * vec4(inPosition, 1.0f);
    currentFramePosition = currentClipPosUnjittered;

    // The jitter is specified in normalized device coordinates, so it must be scaled by w to stay a constant
    // screen-space offset after the perspective divide. It is set to zero when TAA is disabled.
    vec4 currentClipPosJittered = currentClipPosUnjittered;
    currentClipPosJittered.xy += pushConstant.jitter * currentClipPosUnjittered.w;
    gl_Position = currentClipPosJittered;

    vec4 previousClipPositionUnjittered = previousFrameCameraBuffer.proj * previousFrameCameraBuffer.view * previousFrameModelMatrix * vec4(inPosition, 1.0f);
    previousFramePosition = previousClipPositionUnjittered;
}