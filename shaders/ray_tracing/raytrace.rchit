#version 460

#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : enable
#extension GL_GOOGLE_include_directive : enable

#include "../gpu_types.glsl"
#include "../pbr.glsl"
#include "../color.glsl"
#include "../lighting.glsl"
#include "../normal_mapping.glsl"
#include "raycommon.glsl"
#include "gltf_ray_common.glsl"

hitAttributeEXT vec2 attribs;

layout(constant_id = 0) const uint maxLightCount = 100;

layout(location = 0) rayPayloadInEXT RayPayload payload;
layout(location = 1) rayPayloadEXT bool isShadowed;

layout(buffer_reference, scalar) buffer Vertices { Vertex v[]; }; // Positions of an OBJ object
layout(buffer_reference, scalar) buffer Indices { int i[]; }; // OBJ triangle indices
layout(buffer_reference, scalar) buffer Materials { WaveFrontMaterial m[]; }; // Array of all materials on an OBJ object
layout(buffer_reference, scalar) buffer MaterialIndices { int i[]; }; // Material ID for each OBJ triangle

layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;
layout(std140, set = 1, binding = 1) uniform LightBuffer {
	LightData lights[maxLightCount];
} lightBuffer;
layout(std140, set = 2, binding = 0) readonly buffer ObjectBuffer {
	ObjInstance objects[];
} objectBuffer;
layout(set = 3, binding = 0) uniform sampler2D[] textureSamplers;

layout(push_constant) uniform RaytracingPushConstant
{
	int lightCount;
	int frameSinceViewChange;
} pushConstant;

const float SHADOW_RAY_T_MIN = 0.001;
const float SHADOW_RAY_ORIGIN_OFFSET = 0.001;

// Traces an occlusion ray and returns true when the light is blocked
bool traceShadowRay(vec3 origin, vec3 direction, float tMax)
{
	// Alpha-tested geometry relies on the any-hit shader, so shadow rays must not force opacity
	uint flags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT;
	isShadowed = true;
	traceRayEXT(
		topLevelAS,  // acceleration structure
		flags,       // rayFlags
		0xFF,        // cullMask
		0,           // sbtRecordOffset
		0,           // sbtRecordStride
		1,           // missIndex (0 is regular miss while 1 is the shadow miss)
		origin,      // ray origin
		SHADOW_RAY_T_MIN, // ray min range
		direction,   // ray direction
		tMax,        // ray max range
		1            // payload (location = 1)
	);
	return isShadowed;
}

vec3 shadeObjObject(RtInstance rtInstance)
{
	const ObjInstance objResource = objectBuffer.objects[rtInstance.dataIndex];
	Vertices vertices = Vertices(objResource.vertices);
	Indices indices = Indices(objResource.indices);
	Materials materials = Materials(objResource.materials);
	MaterialIndices matIndices = MaterialIndices(objResource.materialIndices);

	const Vertex v0 = vertices.v[indices.i[gl_PrimitiveID * 3]];
	const Vertex v1 = vertices.v[indices.i[gl_PrimitiveID * 3 + 1]];
	const Vertex v2 = vertices.v[indices.i[gl_PrimitiveID * 3 + 2]];

	const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

	// The TLAS instance transform is the authoritative world transform for every instance type
	const mat3 worldToObject = mat3(gl_WorldToObjectEXT[0].xyz, gl_WorldToObjectEXT[1].xyz, gl_WorldToObjectEXT[2].xyz);
	const mat3 normalMatrix = transpose(worldToObject);

	const vec3 localNormal = v0.normal * barycentrics.x + v1.normal * barycentrics.y + v2.normal * barycentrics.z;
	const vec3 normal = normalize(normalMatrix * localNormal);

	const vec3 localPos = v0.position * barycentrics.x + v1.position * barycentrics.y + v2.position * barycentrics.z;
	const vec3 worldPos = gl_ObjectToWorldEXT * vec4(localPos, 1.0);

	const int materialIndex = matIndices.i[gl_PrimitiveID];
	const WaveFrontMaterial mat = materials.m[materialIndex];

	vec3 outputColor = vec3(0.0);
	for (int lightIndex = 0; lightIndex < pushConstant.lightCount; ++lightIndex)
	{
		float lightDistance;
		float lightIntensity;
		const vec3 L = computeLightDirection(lightBuffer.lights[lightIndex], worldPos, lightDistance, lightIntensity);

		vec3 diffuse = computeDiffuseLambertian(mat, L, normal);
		if (mat.textureId >= 0)
		{
			const uint txtId = uint(mat.textureId + objResource.textureOffset);
			const vec2 texCoord = v0.textureCoordinate * barycentrics.x + v1.textureCoordinate * barycentrics.y + v2.textureCoordinate * barycentrics.z;
			diffuse *= texture(textureSamplers[nonuniformEXT(txtId)], texCoord).xyz;
		}

		vec3 specular = vec3(0);
		float attenuation = 1.0;

		if (dot(normal, L) > 0)
		{
			const vec3 origin = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
			if (traceShadowRay(origin, L, lightDistance))
			{
				attenuation = SHADOW_OCCLUDED_ATTENUATION;
			}
			else
			{
				specular = computeSpecularCookTorrance(mat, gl_WorldRayDirectionEXT, L, normal);
			}
		}

		outputColor += vec3(lightIntensity * lightBuffer.lights[lightIndex].color * attenuation * (diffuse + specular));
	}

	return outputColor;
}

vec3 shadeGltfObject(RtInstance rtInstance)
{
	const GltfRtPrimitive primitive = gltfPrimitiveBuffer.primitives[rtInstance.dataIndex + gl_GeometryIndexEXT];
	GltfVertexBuffer vertices = GltfVertexBuffer(primitive.vertices);
	GltfIndices indices = GltfIndices(primitive.indices);

	const uint triangleBase = uint(gl_PrimitiveID) * 3u;
	uint index0;
	uint index1;
	uint index2;
	if (primitive.indexed != 0)
	{
		index0 = indices.i[uint(primitive.firstIndex) + triangleBase];
		index1 = indices.i[uint(primitive.firstIndex) + triangleBase + 1u];
		index2 = indices.i[uint(primitive.firstIndex) + triangleBase + 2u];
	}
	else
	{
		index0 = uint(primitive.firstVertex) + triangleBase;
		index1 = uint(primitive.firstVertex) + triangleBase + 1u;
		index2 = uint(primitive.firstVertex) + triangleBase + 2u;
	}

	const GltfVertexFetch v0 = fetchGltfVertex(vertices, index0);
	const GltfVertexFetch v1 = fetchGltfVertex(vertices, index1);
	const GltfVertexFetch v2 = fetchGltfVertex(vertices, index2);

	const vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

	const mat3 worldToObject = mat3(gl_WorldToObjectEXT[0].xyz, gl_WorldToObjectEXT[1].xyz, gl_WorldToObjectEXT[2].xyz);
	const mat3 normalMatrix = transpose(worldToObject);

	const vec3 localPos = v0.position * barycentrics.x + v1.position * barycentrics.y + v2.position * barycentrics.z;
	const vec3 worldPos = gl_ObjectToWorldEXT * vec4(localPos, 1.0);

	vec3 normal = normalize(normalMatrix * (v0.normal * barycentrics.x + v1.normal * barycentrics.y + v2.normal * barycentrics.z));
	const vec2 uv0 = v0.uv0 * barycentrics.x + v1.uv0 * barycentrics.y + v2.uv0 * barycentrics.z;
	const vec2 uv1 = v0.uv1 * barycentrics.x + v1.uv1 * barycentrics.y + v2.uv1 * barycentrics.z;

	const int materialIndex = primitive.materialIndex;
	const GltfMaterial mat = gltfMaterialBuffer.materials[materialIndex];

	vec4 baseColor = mat.baseColorFactor;
	float perceptualRoughness = mat.roughnessFactor;
	float metallic = mat.metallicFactor;

	if (mat.workflow == PBR_WORKFLOW_METALLIC_ROUGHNESS)
	{
		if (mat.physicalDescriptorTextureSet >= 0)
		{
			const vec2 mrUV = mat.physicalDescriptorTextureSet == 0 ? uv0 : uv1;
			const vec4 mrSample = textureLod(nonuniformEXT(physicalDescriptorMap[materialIndex]), mrUV, 0.0);
			perceptualRoughness = mrSample.g * perceptualRoughness;
			metallic = mrSample.b * metallic;
		}
		else
		{
			perceptualRoughness = clamp(perceptualRoughness, c_MinRoughness, 1.0);
			metallic = clamp(metallic, 0.0, 1.0);
		}

		if (mat.baseColorTextureSet >= 0)
		{
			const vec2 baseColorUV = mat.baseColorTextureSet == 0 ? uv0 : uv1;
			baseColor = SRGBtoLINEAR(textureLod(nonuniformEXT(colorMap[materialIndex]), baseColorUV, 0.0)) * mat.baseColorFactor;
		}
		else
		{
			baseColor = mat.baseColorFactor;
		}
	}

	if (mat.workflow == PBR_WORKFLOW_SPECULAR_GLOSINESS)
	{
		if (mat.physicalDescriptorTextureSet >= 0)
		{
			perceptualRoughness = 1.0 - textureLod(nonuniformEXT(physicalDescriptorMap[materialIndex]), uv0, 0.0).a;
		}
		else
		{
			perceptualRoughness = 0.0;
		}

		const float epsilon = 1e-6;
		vec4 diffuseSample = SRGBtoLINEAR(textureLod(nonuniformEXT(colorMap[materialIndex]), uv0, 0.0));
		vec3 specularSample = SRGBtoLINEAR(textureLod(nonuniformEXT(physicalDescriptorMap[materialIndex]), uv0, 0.0)).rgb;
		float maxSpecular = max(max(specularSample.r, specularSample.g), specularSample.b);

		metallic = pbrConvertMetallic(diffuseSample.rgb, specularSample, maxSpecular);

		vec3 baseColorDiffusePart = diffuseSample.rgb * ((1.0 - maxSpecular) / (1.0 - c_MinRoughness) / max(1.0 - metallic, epsilon)) * mat.diffuseFactor.rgb;
		vec3 baseColorSpecularPart = specularSample - (vec3(c_MinRoughness) * (1.0 - metallic) * (1.0 / max(metallic, epsilon))) * mat.specularFactor.rgb;
		baseColor = vec4(mix(baseColorDiffusePart, baseColorSpecularPart, metallic * metallic), diffuseSample.a);
	}

	const vec4 vertexColor = v0.color * barycentrics.x + v1.color * barycentrics.y + v2.color * barycentrics.z;
	baseColor *= vertexColor;

	// Tangent-space normal mapping. Ray tracing has no screen-space derivatives, so build the
	// tangent from the hit triangle's world-space edges and the normal map's UV set.
	if (mat.normalTextureSet >= 0)
	{
		const vec2 normalUV0 = mat.normalTextureSet == 0 ? v0.uv0 : v0.uv1;
		const vec2 normalUV1 = mat.normalTextureSet == 0 ? v1.uv0 : v1.uv1;
		const vec2 normalUV2 = mat.normalTextureSet == 0 ? v2.uv0 : v2.uv1;
		const vec2 normalUV = mat.normalTextureSet == 0 ? uv0 : uv1;

		const vec3 worldP0 = gl_ObjectToWorldEXT * vec4(v0.position, 1.0);
		const vec3 worldP1 = gl_ObjectToWorldEXT * vec4(v1.position, 1.0);
		const vec3 worldP2 = gl_ObjectToWorldEXT * vec4(v2.position, 1.0);

		const vec3 edge1 = worldP1 - worldP0;
		const vec3 edge2 = worldP2 - worldP0;
		const vec2 duv1 = normalUV1 - normalUV0;
		const vec2 duv2 = normalUV2 - normalUV0;
		const float uvDeterminant = duv1.x * duv2.y - duv1.y * duv2.x;

		if (abs(uvDeterminant) > 1e-8)
		{
			const vec3 tangent = (edge1 * duv2.y - edge2 * duv1.y) / uvDeterminant;
			const vec3 projectedTangent = tangent - normal * dot(normal, tangent);
			if (dot(projectedTangent, projectedTangent) > 1e-12)
			{
				const vec3 T = normalize(projectedTangent);
				// glTF V grows downwards in image space; -cross(N, T) matches the raster paths
				const vec3 B = -normalize(cross(normal, T));

				vec3 tangentNormal = textureLod(nonuniformEXT(normalMap[materialIndex]), normalUV, 0.0).xyz * 2.0 - 1.0;
				tangentNormal.xy *= mat.normalScale;
				tangentNormal = normalize(tangentNormal);
				normal = normalize(mat3(T, B, normal) * tangentNormal);
			}
		}
	}

	if (primitive.doubleSided != 0 && dot(normal, gl_WorldRayDirectionEXT) > 0.0)
	{
		normal = -normal;
	}

	const vec3 f0 = vec3(0.04);
	vec3 diffuseColor = baseColor.rgb * (vec3(1.0) - f0);
	diffuseColor *= 1.0 - metallic;

	const float alphaRoughness = perceptualRoughness * perceptualRoughness;
	vec3 specularColor = mix(f0, baseColor.rgb, metallic);

	float reflectance = max(max(specularColor.r, specularColor.g), specularColor.b);
	float reflectance90 = clamp(reflectance * 25.0, 0.0, 1.0);
	vec3 specularEnvironmentR0 = specularColor;
	vec3 specularEnvironmentR90 = vec3(1.0) * reflectance90;

	const vec3 viewDir = normalize(-gl_WorldRayDirectionEXT);

	vec3 outputColor = vec3(0.0);
	for (int lightIndex = 0; lightIndex < pushConstant.lightCount; ++lightIndex)
	{
		float lightDistance;
		float lightIntensity;
		const vec3 L = computeLightDirection(lightBuffer.lights[lightIndex], worldPos, lightDistance, lightIntensity);

		float attenuation = 1.0;
		const vec3 origin = worldPos + normal * SHADOW_RAY_ORIGIN_OFFSET;
		if (traceShadowRay(origin, L, lightDistance))
		{
			attenuation = SHADOW_OCCLUDED_ATTENUATION;
		}

		const vec3 H = normalize(viewDir + L);
		float NdotL = clamp(dot(normal, L), 0.001, 1.0);
		float NdotV = clamp(abs(dot(normal, viewDir)), 0.001, 1.0);
		float NdotH = clamp(dot(normal, H), 0.0, 1.0);
		float LdotH = clamp(dot(L, H), 0.0, 1.0);
		float VdotH = clamp(dot(viewDir, H), 0.0, 1.0);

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

		const vec3 F = pbrSpecularReflection(pbrInputs);
		const float G = pbrGeometricOcclusion(pbrInputs);
		const float D = pbrMicrofacetDistribution(pbrInputs);

		const vec3 diffuseContrib = (1.0 - F) * pbrDiffuse(pbrInputs);
		const vec3 specContrib = F * G * D / (4.0 * NdotL * NdotV);

		outputColor += NdotL * lightIntensity * lightBuffer.lights[lightIndex].color * attenuation * (diffuseContrib + specContrib);
	}

	if (mat.occlusionTextureSet >= 0)
	{
		const vec2 aoUV = mat.occlusionTextureSet == 0 ? uv0 : uv1;
		outputColor *= textureLod(nonuniformEXT(aoMap[materialIndex]), aoUV, 0.0).r;
	}

	vec3 emissive = mat.emissiveFactor.rgb * mat.emissiveStrength;
	if (mat.emissiveTextureSet >= 0)
	{
		const vec2 emissiveUV = mat.emissiveTextureSet == 0 ? uv0 : uv1;
		emissive *= SRGBtoLINEAR(textureLod(nonuniformEXT(emissiveMap[materialIndex]), emissiveUV, 0.0)).rgb;
	}
	outputColor += emissive;

	return outputColor;
}

void main()
{
	const RtInstance rtInstance = rtInstanceBuffer.rtInstances[gl_InstanceCustomIndexEXT];
	payload.hitValue = rtInstance.kind == 0 ? shadeObjObject(rtInstance) : shadeGltfObject(rtInstance);
}
