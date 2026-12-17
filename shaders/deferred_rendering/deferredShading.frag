#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_debug_printf : enable
#extension GL_EXT_buffer_reference2 : require

#include "../gpu_types.glsl"
#include "../pbr.glsl"
#include "../color.glsl"
#include "../lighting.glsl"
#include "../normal_mapping.glsl"
#include "../shadow_sampling.glsl"

layout(constant_id = 0) const uint maxLightCount = 100;
layout(constant_id = 1) const uint totalMaterialCount = 10000;

layout (push_constant) uniform PushConstants {
	vec3 cameraPos;
	int lightCount;
} pushConstants;

layout (location = 0) in vec2 inUV;
layout (location = 0) out vec4 outColor;
// TODO populate and test ourColor and outVelocity for postprocessing
//layout(location = 1) out vec4 outColorCopy;
//layout(location = 2) out vec4 outVelocity;

// Scene bindings
layout(set = 0, binding = 0) uniform CurrentFrameCameraBuffer {
    mat4 view;
    mat4 proj;
} currentFrameCameraBuffer;

layout(std140, set = 0, binding = 1) uniform LightBuffer {
	LightData lights[maxLightCount];
} lightBuffer;

// Geometry buffer
layout (set = 1, binding = 0) uniform sampler2D samplerPosition;
layout (set = 1, binding = 1) uniform sampler2D samplerNormal;
layout (set = 1, binding = 2) uniform sampler2D samplerUV0;
layout (set = 1, binding = 3) uniform sampler2D samplerUV1;
layout (set = 1, binding = 4) uniform sampler2D samplerColor0;
layout (set = 1, binding = 5) uniform sampler2D samplerMaterialIndex;

// Texture samplers
layout (set = 2, binding = 0) uniform sampler2D colorMap[totalMaterialCount];
layout (set = 2, binding = 1) uniform sampler2D physicalDescriptorMap[totalMaterialCount];
layout (set = 2, binding = 2) uniform sampler2D normalMap[totalMaterialCount];
layout (set = 2, binding = 3) uniform sampler2D aoMap[totalMaterialCount];
layout (set = 2, binding = 4) uniform sampler2D emissiveMap[totalMaterialCount];

// Material buffer
layout(std430, set = 3, binding = 0) buffer SSBO
{
   GltfMaterial materials[];
};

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


// Samples a material texture with the UV0/UV1 derivatives recorded by the geometry pass. That keeps the mip
// level identical to the forward path. This has to be a macro: passing nonuniform sampler array elements as
// function arguments produces invalid SPIR-V.
#define SAMPLE_MATERIAL_TEXTURE(tex, textureSet, uv0, uv1) ((textureSet) == 0 ? textureGrad((tex), (uv0), uv0Dx, uv0Dy) : textureGrad((tex), (uv1), uv1Dx, uv1Dy))

// Find the normal for this fragment, pulling either from a predefined normal map
// or from the interpolated mesh normal and tangent attributes.
vec3 getNormal(GltfMaterial material, vec3 sampledPosition, vec3 sampledNormal, vec2 sampledUV0, vec2 sampledUV1, int sampledMaterialIndex, vec2 uv0Dx, vec2 uv0Dy, vec2 uv1Dx, vec2 uv1Dy)
{
	// Perturb normal, see http://www.thetenthplanet.de/archives/1180
	vec3 tangentNormal = SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(normalMap[sampledMaterialIndex]), material.normalTextureSet, sampledUV0, sampledUV1).xyz * 2.0 - 1.0;
	tangentNormal.xy *= material.normalScale;
	tangentNormal = normalize(tangentNormal);

	vec2 st1 = material.normalTextureSet == 0 ? uv0Dx : uv1Dx;
	vec2 st2 = material.normalTextureSet == 0 ? uv0Dy : uv1Dy;

	return applyTangentSpaceNormal(
		tangentNormal,
		sampledNormal,
		dFdx(sampledPosition),
		dFdy(sampledPosition),
		st1,
		st2);
}


void main()
{
	// Get info from geometry buffer
	vec4 sampledNormal4 = texture(nonuniformEXT(samplerNormal), inUV);
	vec3 sampledNormal = sampledNormal4.rgb;
	if (sampledNormal.x == 0.0 && sampledNormal.y == 0.0 && sampledNormal.z == 0.0) {
		outColor = vec4(0.18, 0.18, 0.133, 1.0); // Set background color
		return;
	}

	vec4 sampledPosition4 = texture(nonuniformEXT(samplerPosition), inUV);
	vec3 sampledPosition = sampledPosition4.rgb;
	vec4 sampledUV01 = texture(nonuniformEXT(samplerUV0), inUV);
	vec2 sampledUV0 = sampledUV01.rg;
	vec4 sampledUV14 = texture(nonuniformEXT(samplerUV1), inUV);
	vec2 sampledUV1 = sampledUV14.rg;
	vec4 sampledColor0 = texture(nonuniformEXT(samplerColor0), inUV).rgba;
	vec4 sampledMaterialIndex4 = texture(nonuniformEXT(samplerMaterialIndex), inUV);
	int sampledMaterialIndex = int(sampledMaterialIndex4.r);
	const bool isFrontFacing = sampledMaterialIndex4.g > 0.5;

	// UV0/UV1 derivatives were written by the geometry pass in the unused channels. Reusing them with textureGrad
	// keeps the material texture mip selection identical to the forward path instead of differentiating G-buffer
	// UVs that are discontinuous between adjacent leaves/cards.
	const vec2 uv0Dx = vec2(sampledPosition4.a, sampledNormal4.a);
	const vec2 uv0Dy = sampledUV01.ba;
	const vec2 uv1Dx = sampledUV14.ba;
	const vec2 uv1Dy = sampledMaterialIndex4.ba;

	GltfMaterial material = materials[sampledMaterialIndex];

	vec4 baseColor = material.baseColorFactor;
	float perceptualRoughness = material.roughnessFactor;
	float metallic = material.metallicFactor;

	if (material.workflow == PBR_WORKFLOW_METALLIC_ROUGHNESS || material.workflow == PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES)
	{
		if (material.physicalDescriptorTextureSet > -1)
		{
			vec4 mrSample = SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(physicalDescriptorMap[sampledMaterialIndex]), material.physicalDescriptorTextureSet, sampledUV0, sampledUV1);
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
			vec4 baseColorSample = SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(colorMap[sampledMaterialIndex]), material.baseColorTextureSet, sampledUV0, sampledUV1);
			// Converted OBJ materials keep their diffuse textures in SRGB image views, so the sampler already
			// returned linear colour; glTF color maps are UNORM and are decoded here instead.
			if (material.workflow == PBR_WORKFLOW_METALLIC_ROUGHNESS)
			{
				baseColorSample = SRGBtoLINEAR(baseColorSample);
			}
			baseColor = baseColorSample * material.baseColorFactor;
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
			perceptualRoughness = 1.0 - SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(physicalDescriptorMap[sampledMaterialIndex]), material.physicalDescriptorTextureSet, sampledUV0, sampledUV1).a;
		}
		else
		{
			perceptualRoughness = 0.0;
		}

		const float epsilon = 1e-6;
		vec4 diffuseSample = SRGBtoLINEAR(SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(colorMap[sampledMaterialIndex]), 0, sampledUV0, sampledUV1));
		vec3 specularSample = SRGBtoLINEAR(SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(physicalDescriptorMap[sampledMaterialIndex]), 0, sampledUV0, sampledUV1)).rgb;
		float maxSpecular = max(max(specularSample.r, specularSample.g), specularSample.b);

		metallic = pbrConvertMetallic(diffuseSample.rgb, specularSample, maxSpecular);

		vec3 baseColorDiffusePart = diffuseSample.rgb * ((1.0 - maxSpecular) / (1.0 - c_MinRoughness) / max(1.0 - metallic, epsilon)) * material.diffuseFactor.rgb;
		vec3 baseColorSpecularPart = specularSample - (vec3(c_MinRoughness) * (1.0 - metallic) * (1.0 / max(metallic, epsilon))) * material.specularFactor.rgb;
		baseColor = vec4(mix(baseColorDiffusePart, baseColorSpecularPart, metallic * metallic), diffuseSample.a);
	}

	baseColor *= sampledColor0;

	const vec3 f0 = vec3(0.04);
	vec3 diffuseColor = baseColor.rgb * (vec3(1.0) - f0);
	diffuseColor *= 1.0 - metallic;

	const float alphaRoughness = perceptualRoughness * perceptualRoughness;
	vec3 specularColor = mix(f0, baseColor.rgb, metallic);

	float reflectance = max(max(specularColor.r, specularColor.g), specularColor.b);
	float reflectance90 = clamp(reflectance * 25.0, 0.0, 1.0);
	vec3 specularEnvironmentR0 = specularColor;
	vec3 specularEnvironmentR90 = vec3(1.0) * reflectance90;

	vec3 n = (material.normalTextureSet > -1) ? getNormal(material, sampledPosition, sampledNormal, sampledUV0, sampledUV1, sampledMaterialIndex, uv0Dx, uv0Dy, uv1Dx, uv1Dy) : normalize(sampledNormal);
	if (!isFrontFacing)
	{
		n = -n;
	}
	vec3 v = normalize(pushConstants.cameraPos - sampledPosition);

	vec3 color = vec3(0.0);

	// Kept for the PBR equation debug view; they hold the last evaluated light
	vec3 diffuseContrib = vec3(0.0);
	vec3 specContrib = vec3(0.0);
	vec3 F = vec3(0.0);
	float G = 0.0;
	float D = 0.0;

	const float viewDepth = -(currentFrameCameraBuffer.view * vec4(sampledPosition, 1.0)).z;
	for (int lightIndex = 0; lightIndex < pushConstants.lightCount; ++lightIndex)
	{
		float lightDistance;
		float lightIntensity;
		const vec3 l = computeLightDirection(lightBuffer.lights[lightIndex], sampledPosition, lightDistance, lightIntensity);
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
		const float lightShadowFactor = shadowFactor(lightBuffer.lights[lightIndex], sampledPosition, n, viewDepth);
		color += NdotL * lightIntensity * lightShadowFactor * lightBuffer.lights[lightIndex].color * (diffuseContrib + specContrib);
	}

	if (material.occlusionTextureSet > -1)
	{
		float ao = SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(aoMap[sampledMaterialIndex]), material.occlusionTextureSet, sampledUV0, sampledUV1).r;
		color *= ao;
	}

	vec3 emissive = material.emissiveFactor.rgb * material.emissiveStrength;
	if (material.emissiveTextureSet > -1)
	{
		emissive *= SRGBtoLINEAR(SAMPLE_MATERIAL_TEXTURE(nonuniformEXT(emissiveMap[sampledMaterialIndex]), material.emissiveTextureSet, sampledUV0, sampledUV1)).rgb;
	}
	color += emissive;

	outColor = vec4(color, baseColor.a);

	// Shader inputs debug visualization
	if (debugViewInputs > 0.0) {
		int index = int(debugViewInputs);
		switch (index) {
			case 1:
				outColor.rgba = material.baseColorTextureSet < 0
					? vec4(1.0f)
					: material.baseColorTextureSet == 0
						? textureGrad(nonuniformEXT(colorMap[sampledMaterialIndex]), sampledUV0, uv0Dx, uv0Dy)
						: texture(nonuniformEXT(colorMap[sampledMaterialIndex]), sampledUV1);
				break;
			case 2:
				outColor.rgb = (material.normalTextureSet > -1) ? texture(nonuniformEXT(normalMap[sampledMaterialIndex]), material.normalTextureSet == 0 ? sampledUV0 : sampledUV1).rgb : normalize(sampledNormal);
				break;
			case 3:
				outColor.rgb = (material.occlusionTextureSet > -1) ? texture(nonuniformEXT(aoMap[sampledMaterialIndex]), material.occlusionTextureSet == 0 ? sampledUV0 : sampledUV1).rrr : vec3(0.0f);
				break;
			case 4:
				outColor.rgb = (material.emissiveTextureSet > -1) ? texture(nonuniformEXT(emissiveMap[sampledMaterialIndex]), material.emissiveTextureSet == 0 ? sampledUV0 : sampledUV1).rgb : vec3(0.0f);
				break;
			case 5:
				outColor.rgb = texture(nonuniformEXT(physicalDescriptorMap[sampledMaterialIndex]), sampledUV0).bbb;
				break;
			case 6:
				outColor.rgb = texture(nonuniformEXT(physicalDescriptorMap[sampledMaterialIndex]), sampledUV0).ggg;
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
}
