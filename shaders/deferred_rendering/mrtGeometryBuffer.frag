#version 460
#extension GL_GOOGLE_include_directive : require

#include "../gpu_types.glsl"

// This file is compiled twice by shaders/compile_shaders.bat:
//   mrtGeometryBuffer.frag.spv          - opaque variant, no ALPHA_TEST
//   mrtGeometryBufferAlphaTest.frag.spv - masked variant, compiled with -DALPHA_TEST=1
// ALPHA_TEST is a build-time define rather than a runtime branch because the presence of discard forces late
// depth/stencil tests for the entire draw, which saw a 66% hit to FPS. The opaque variant therefore contains
// no discard and keeps early-Z; the masked variant is used only for glTF alphaMode=MASK primitives, samples the
// forward path's per-material base-color descriptor set (set 3), and rejects texels below alphaCutoff before
// anything reaches the G-buffer. It exists because writing masked foliage as opaque made transparent card regions
// occlude the scene, and discarding later in the deferred lighting pass left white clear-colour holes.
layout (location = 0) in vec3 inWorldPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV0;
layout (location = 3) in vec2 inUV1;
layout (location = 4) in vec4 inColor0;

layout (location = 0) out vec4 outPosition;
layout (location = 1) out vec4 outNormal;
layout (location = 2) out vec4 outUV0;
layout (location = 3) out vec4 outUV1;
layout (location = 4) out vec4 outColor0;
layout (location = 5) out vec4 outMaterialIndex;

layout (push_constant) uniform PushConstants {
	uvec4 morphInfo;
	int materialIndex;
	int baseColorTextureSet;
	float alphaMaskCutoff;
	int alphaMask;
	float baseColorAlpha;
} pushConstants;

#ifdef ALPHA_TEST
layout (set = 3, binding = 0) uniform sampler2D colorMap;
#endif

void main() 
{
#ifdef ALPHA_TEST
	// Alpha-masked geometry is drawn with a separate pipeline variant so that the opaque geometry pass keeps
	// early depth testing enabled: a discard anywhere in the shader disables it for the whole draw call.
	if (pushConstants.alphaMask == 1)
	{
		float alpha = pushConstants.baseColorAlpha;
		if (pushConstants.baseColorTextureSet > -1)
		{
			vec2 uv = pushConstants.baseColorTextureSet == 0 ? inUV0 : inUV1;
			alpha *= texture(colorMap, uv).a;
		}
		if (alpha < pushConstants.alphaMaskCutoff)
		{
			discard;
		}
	}
#endif

	// TODO: this data is not packed together efficiently (eg. uv0 and uv1 can be put into a single output of size vec4' the material index can be packed with the position or normal)
	
	// Unused channels carry the per-primitive screen-space derivatives of UV0 and UV1. The deferred pass uses
	// them with textureGrad so material textures select the same mip levels as the forward path; differentiating
	// the UVs after they have been written to the G-buffer is wrong at leaf/card boundaries.
	outPosition = vec4(inWorldPos, dFdx(inUV0).x);
	outNormal = vec4(inNormal, dFdx(inUV0).y);
	outUV0 = vec4(inUV0, dFdy(inUV0));
	outUV1 = vec4(inUV1, dFdx(inUV1));
	outColor0 = inColor0;
	// .g records gl_FrontFacing so the lighting pass can flip normals for double-sided materials;
	// .ba carry the screen-space derivatives of UV1
	outMaterialIndex = vec4(float(pushConstants.materialIndex), gl_FrontFacing ? 1.0f : 0.0f, dFdy(inUV1));
}
