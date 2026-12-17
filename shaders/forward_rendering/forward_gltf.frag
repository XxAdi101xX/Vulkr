/* Copyright (c) 2018-2023, Sascha Willems
 *
 * SPDX-License-Identifier: MIT
 *
 * Note that this file has been modified to integrate into the Vulkr engine, but the core logic remains the same and is covered under the license above.
 */

// PBR shader based on the Khronos WebGL PBR implementation
// See https://github.com/KhronosGroup/glTF-WebGL-PBR
// Supports both metallic roughness and specular glossiness inputs

#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference2 : require

#include "../gpu_types.glsl"
#include "../pbr.glsl"
#include "../color.glsl"
#include "../lighting.glsl"
#include "../normal_mapping.glsl"
#include "../shadow_sampling.glsl"

layout(constant_id = 0) const uint maxLightCount = 100;

layout (location = 0) in vec3 inWorldPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV0;
layout (location = 3) in vec2 inUV1;
layout (location = 4) in vec4 inColor0;

// Scene bindings
layout(set = 0, binding = 0) uniform CurrentFrameCameraBuffer {
    mat4 view;
    mat4 proj;
} currentFrameCameraBuffer;

layout(std140, set = 0, binding = 1) uniform LightBuffer {
	LightData lights[maxLightCount];
} lightBuffer;

/*
layout (set = 0, binding = 1) uniform UBOParams {
	vec4 lightDir;
	float exposure;
	float gamma;
	float prefilteredCubeMipLevels;
	float scaleIBLAmbient;
	float debugViewInputs;
	float debugViewEquation;
} uboParams;
*/

float debugViewInputs = 0.0;
float debugViewEquation = 0.0;

/*
layout (set = 0, binding = 2) uniform samplerCube samplerIrradiance;
layout (set = 0, binding = 3) uniform samplerCube prefilteredMap;
layout (set = 0, binding = 4) uniform sampler2D samplerBRDFLUT;
*/

// Textures
layout (set = 2, binding = 0) uniform sampler2D colorMap;
layout (set = 2, binding = 1) uniform sampler2D physicalDescriptorMap;
layout (set = 2, binding = 2) uniform sampler2D normalMap;
layout (set = 2, binding = 3) uniform sampler2D aoMap;
layout (set = 2, binding = 4) uniform sampler2D emissiveMap;

// Properties
layout(std430, set = 4, binding = 0) buffer SSBO
{
   GltfMaterial materials[];
};

layout (push_constant) uniform PushConstants {
	vec3 cameraPos;
	int materialIndex;
	int lightCount;
	int padding;
	vec2 jitter;
	uvec4 morphInfo;
} pushConstants;

layout(location = 0) out vec4 outColor;
// glTF instances are not animated, so their motion vector is zero; the attachment still has to be written because
// the pipeline has to use the same blend state for every color attachment (independent blending is not enabled)
layout(location = 1) out vec4 outVelocity;


// Find the normal for this fragment, pulling either from a predefined normal map
// or from the interpolated mesh normal and tangent attributes.
vec3 getNormal(GltfMaterial material)
{
	// Perturb normal, see http://www.thetenthplanet.de/archives/1180
	const vec2 normalUV = material.normalTextureSet == 0 ? inUV0 : inUV1;
	vec3 tangentNormal = texture(normalMap, normalUV).xyz * 2.0 - 1.0;
	tangentNormal.xy *= material.normalScale;
	tangentNormal = normalize(tangentNormal);

	return applyTangentSpaceNormal(
		tangentNormal,
		inNormal,
		dFdx(inWorldPos),
		dFdy(inWorldPos),
		dFdx(normalUV),
		dFdy(normalUV));
}


void main()
{
	GltfMaterial material = materials[pushConstants.materialIndex];

	// Alpha test once, before the light loop
	vec4 baseColor = material.baseColorFactor;
	if (material.alphaMask == 1.0f)
	{
		if (material.baseColorTextureSet > -1)
		{
			baseColor = SRGBtoLINEAR(texture(colorMap, material.baseColorTextureSet == 0 ? inUV0 : inUV1)) * material.baseColorFactor;
		}
		if (baseColor.a < material.alphaMaskCutoff)
		{
			discard;
		}
	}

	float perceptualRoughness = material.roughnessFactor;
	float metallic = material.metallicFactor;

	if (material.workflow == PBR_WORKFLOW_METALLIC_ROUGHNESS)
	{
		if (material.physicalDescriptorTextureSet > -1)
		{
			vec4 mrSample = texture(physicalDescriptorMap, material.physicalDescriptorTextureSet == 0 ? inUV0 : inUV1);
			perceptualRoughness = mrSample.g * perceptualRoughness;
			metallic = mrSample.b * metallic;
		}
		else
		{
			perceptualRoughness = clamp(perceptualRoughness, c_MinRoughness, 1.0);
			metallic = clamp(metallic, 0.0, 1.0);
		}

		if (material.baseColorTextureSet > -1)
		{
			baseColor = SRGBtoLINEAR(texture(colorMap, material.baseColorTextureSet == 0 ? inUV0 : inUV1)) * material.baseColorFactor;
		}
		else
		{
			baseColor = material.baseColorFactor;
		}
	}

	if (material.workflow == PBR_WORKFLOW_SPECULAR_GLOSINESS)
	{
		if (material.physicalDescriptorTextureSet > -1)
		{
			perceptualRoughness = 1.0 - texture(physicalDescriptorMap, material.physicalDescriptorTextureSet == 0 ? inUV0 : inUV1).a;
		}
		else
		{
			perceptualRoughness = 0.0;
		}

		const float epsilon = 1e-6;
		vec4 diffuseSample = SRGBtoLINEAR(texture(colorMap, inUV0));
		vec3 specularSample = SRGBtoLINEAR(texture(physicalDescriptorMap, inUV0)).rgb;
		float maxSpecular = max(max(specularSample.r, specularSample.g), specularSample.b);

		metallic = pbrConvertMetallic(diffuseSample.rgb, specularSample, maxSpecular);

		vec3 baseColorDiffusePart = diffuseSample.rgb * ((1.0 - maxSpecular) / (1.0 - c_MinRoughness) / max(1.0 - metallic, epsilon)) * material.diffuseFactor.rgb;
		vec3 baseColorSpecularPart = specularSample - (vec3(c_MinRoughness) * (1.0 - metallic) * (1.0 / max(metallic, epsilon))) * material.specularFactor.rgb;
		baseColor = vec4(mix(baseColorDiffusePart, baseColorSpecularPart, metallic * metallic), diffuseSample.a);
	}

	baseColor *= inColor0;

	const vec3 f0 = vec3(0.04);
	vec3 diffuseColor = baseColor.rgb * (vec3(1.0) - f0);
	diffuseColor *= 1.0 - metallic;

	const float alphaRoughness = perceptualRoughness * perceptualRoughness;
	vec3 specularColor = mix(f0, baseColor.rgb, metallic);

	float reflectance = max(max(specularColor.r, specularColor.g), specularColor.b);
	float reflectance90 = clamp(reflectance * 25.0, 0.0, 1.0);
	vec3 specularEnvironmentR0 = specularColor;
	vec3 specularEnvironmentR90 = vec3(1.0) * reflectance90;

	vec3 n = (material.normalTextureSet > -1) ? getNormal(material) : normalize(inNormal);
	if (!gl_FrontFacing)
	{
		n = -n;
	}
	vec3 v = normalize(pushConstants.cameraPos - inWorldPos);

	vec3 color = vec3(0.0);

	// Kept for the PBR equation debug view; they hold the last evaluated light
	vec3 diffuseContrib = vec3(0.0);
	vec3 specContrib = vec3(0.0);
	vec3 F = vec3(0.0);
	float G = 0.0;
	float D = 0.0;

	const float viewDepth = -(currentFrameCameraBuffer.view * vec4(inWorldPos, 1.0)).z;
	for (int lightIndex = 0; lightIndex < pushConstants.lightCount; ++lightIndex)
	{
		float lightDistance;
		float lightIntensity;
		const vec3 l = computeLightDirection(lightBuffer.lights[lightIndex], inWorldPos, lightDistance, lightIntensity);
		if (lightIntensity <= LIGHT_INTENSITY_EPSILON)
		{
			continue;
		}

		vec3 h = normalize(l + v);
		float NdotL = clamp(dot(n, l), 0.001, 1.0);
		float NdotV = clamp(abs(dot(n, v)), 0.001, 1.0);
		float NdotH = clamp(dot(n, h), 0.0, 1.0);
		float LdotH = clamp(dot(l, h), 0.0, 1.0);
		float VdotH = clamp(dot(v, h), 0.0, 1.0);

		PBRInfo pbrInputs = PBRInfo(
			NdotL,
			NdotV,
			NdotH,
			LdotH,
			VdotH,
			perceptualRoughness,
			metallic,
			specularEnvironmentR0,
			specularEnvironmentR90,
			alphaRoughness,
			diffuseColor,
			specularColor
		);

		F = pbrSpecularReflection(pbrInputs);
		G = pbrGeometricOcclusion(pbrInputs);
		D = pbrMicrofacetDistribution(pbrInputs);

		diffuseContrib = (1.0 - F) * pbrDiffuse(pbrInputs);
		specContrib = F * G * D / (4.0 * NdotL * NdotV);
		const float lightShadowFactor = shadowFactor(lightBuffer.lights[lightIndex], inWorldPos, n, viewDepth);
		color += NdotL * lightIntensity * lightShadowFactor * lightBuffer.lights[lightIndex].color * (diffuseContrib + specContrib);
	}

	if (material.occlusionTextureSet > -1)
	{
		float ao = texture(aoMap, material.occlusionTextureSet == 0 ? inUV0 : inUV1).r;
		color *= ao;
	}

	vec3 emissive = material.emissiveFactor.rgb * material.emissiveStrength;
	if (material.emissiveTextureSet > -1)
	{
		emissive *= SRGBtoLINEAR(texture(emissiveMap, material.emissiveTextureSet == 0 ? inUV0 : inUV1)).rgb;
	}
	color += emissive;

	outColor = vec4(color, baseColor.a);

	// Shader inputs debug visualization
	if (debugViewInputs > 0.0) {
		int index = int(debugViewInputs);
		switch (index) {
			case 1:
				outColor.rgba = material.baseColorTextureSet > -1 ? texture(colorMap, material.baseColorTextureSet == 0 ? inUV0 : inUV1) : vec4(1.0f);
				break;
			case 2:
				outColor.rgb = (material.normalTextureSet > -1) ? texture(normalMap, material.normalTextureSet == 0 ? inUV0 : inUV1).rgb : normalize(inNormal);
				break;
			case 3:
				outColor.rgb = (material.occlusionTextureSet > -1) ? texture(aoMap, material.occlusionTextureSet == 0 ? inUV0 : inUV1).rrr : vec3(0.0f);
				break;
			case 4:
				outColor.rgb = (material.emissiveTextureSet > -1) ? texture(emissiveMap, material.emissiveTextureSet == 0 ? inUV0 : inUV1).rgb : vec3(0.0f);
				break;
			case 5:
				outColor.rgb = texture(physicalDescriptorMap, inUV0).bbb;
				break;
			case 6:
				outColor.rgb = texture(physicalDescriptorMap, inUV0).ggg;
				break;
		}
		outColor = SRGBtoLINEAR(outColor);
	}

	// PBR equation debug visualization
	// "none", "Diff (l,n)", "F (l,h)", "G (l,v,h)", "D (h)", "Specular"
	if (debugViewEquation > 0.0) {
		int index = int(debugViewEquation);
		switch (index) {
			case 1:
				outColor.rgb = diffuseContrib;
				break;
			case 2:
				outColor.rgb = F;
				break;
			case 3:
				outColor.rgb = vec3(G);
				break;
			case 4: 
				outColor.rgb = vec3(D);
				break;
			case 5:
				outColor.rgb = specContrib;
				break;				
		}
	}

	outVelocity = vec4(0.0, 0.0, 0.0, 1.0);
}