/* Copyright (c) 2026 Adithya Venkatarao
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#version 460

#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_nonuniform_qualifier : require

#include "../gpu_types.glsl"

layout(constant_id = 0) const uint totalMaterialCount = 1;

layout (location = 0) in vec2 inUV0;
layout (location = 1) in vec2 inUV1;

layout(set = 2, binding = 0) uniform sampler2D colorMap[totalMaterialCount];

layout(std430, set = 3, binding = 0) buffer MaterialBuffer
{
	GltfMaterial materials[];
};

layout(push_constant) uniform ShadowPushConstants
{
	mat4 viewProj;
	uvec4 morphInfo;
	int materialIndex;
	int padding[3];
} pushConstants;

void main()
{
	const GltfMaterial material = materials[pushConstants.materialIndex];
	if (material.alphaMask == 1.0)
	{
		float alpha = material.baseColorFactor.a;
		if (material.baseColorTextureSet > -1)
		{
			const vec2 uv = material.baseColorTextureSet == 0 ? inUV0 : inUV1;
			alpha *= texture(colorMap[nonuniformEXT(pushConstants.materialIndex)], uv).a;
		}
		if (alpha < material.alphaMaskCutoff)
		{
			discard;
		}
	}
}
