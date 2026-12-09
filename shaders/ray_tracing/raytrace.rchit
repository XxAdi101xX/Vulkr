#version 460

#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : enable
#extension GL_GOOGLE_include_directive : enable

#include "../common.glsl"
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

vec4 SRGBtoLINEAR(vec4 srgbIn)
{
	const vec3 bLess = step(vec3(0.04045), srgbIn.xyz);
	const vec3 linOut = mix(srgbIn.xyz / vec3(12.92), pow((srgbIn.xyz + vec3(0.055)) / vec3(1.055), vec3(2.4)), bLess);
	return vec4(linOut, srgbIn.w);
}

vec3 computeLightDirection(int lightIndex, vec3 worldPos, out float lightDistance, out float lightIntensity)
{
	const LightData light = lightBuffer.lights[lightIndex];
	lightDistance = 100000.0;
	lightIntensity = light.intensity;

	if (light.type == 0) // Point light
	{
		const vec3 lightDir = light.position - worldPos;
		lightDistance = length(lightDir);
		lightIntensity = light.intensity / (lightDistance * lightDistance);
		return normalize(lightDir);
	}
	else // Directional light
	{
		const vec3 lightDir = vec3(
			sin(radians(light.rotation.x)) * cos(radians(light.rotation.y)),
			sin(radians(light.rotation.y)),
			cos(radians(light.rotation.x)) * cos(radians(light.rotation.y))
		);
		lightIntensity *= 0.01;
		return normalize(lightDir);
	}
}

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
		0.001,       // ray min range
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
		const vec3 L = computeLightDirection(lightIndex, worldPos, lightDistance, lightIntensity);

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
				attenuation = 0.3;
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
	const vec2 baseColorUV = primitive.baseColorTextureSet == 0 ? uv0 : uv1;

	vec4 baseColor = mat.baseColorFactor;
	if (primitive.baseColorTextureSet >= 0)
	{
		baseColor *= texture(nonuniformEXT(colorMap[materialIndex]), baseColorUV);
	}

	float perceptualRoughness = mat.roughnessFactor;
	float metallic = mat.metallicFactor;
	if (mat.physicalDescriptorTextureSet >= 0)
	{
		const vec2 mrUV = mat.physicalDescriptorTextureSet == 0 ? uv0 : uv1;
		const vec4 mrSample = texture(nonuniformEXT(physicalDescriptorMap[materialIndex]), mrUV);
		perceptualRoughness = mrSample.g * mat.roughnessFactor;
		metallic = mrSample.b * mat.metallicFactor;
	}
	perceptualRoughness = clamp(perceptualRoughness, 0.05, 1.0);
	metallic = clamp(metallic, 0.0, 1.0);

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

	const vec3 albedo = baseColor.rgb;
	if (primitive.doubleSided != 0 && dot(normal, gl_WorldRayDirectionEXT) > 0.0)
	{
		normal = -normal;
	}

	const vec3 viewDir = normalize(-gl_WorldRayDirectionEXT);
	const float NdotV = max(dot(normal, viewDir), 0.001);
	const vec3 f0 = mix(vec3(0.04), albedo, metallic);
	const vec3 diffuseColor = albedo * (1.0 - metallic);

	vec3 outputColor = vec3(0.0);
	for (int lightIndex = 0; lightIndex < pushConstant.lightCount; ++lightIndex)
	{
		float lightDistance;
		float lightIntensity;
		const vec3 L = computeLightDirection(lightIndex, worldPos, lightDistance, lightIntensity);
		const float NdotL = max(dot(normal, L), 0.0);
		if (NdotL <= 0.0)
		{
			continue;
		}

		float attenuation = 1.0;
		const vec3 origin = worldPos + normal * 0.001;
		if (traceShadowRay(origin, L, lightDistance))
		{
			attenuation = 0.3;
		}

		const vec3 H = normalize(viewDir + L);
		const float VdotH = max(dot(viewDir, H), 0.0);
		const float D = D_TrowbridgeReitzGGX(normal, H, perceptualRoughness);
		const float G = G_Smith(normal, viewDir, L, perceptualRoughness);
		const vec3 F = F_Schlick(VdotH, f0);
		const vec3 specular = D * G * F / (4.0 * NdotV * NdotL + 0.001);
		const vec3 diffuse = diffuseColor / 3.14159265;

		const vec3 radiance = lightBuffer.lights[lightIndex].color * lightIntensity * attenuation;
		outputColor += radiance * (diffuse + specular) * NdotL;
	}

	vec3 emissive = mat.emissiveFactor.rgb * mat.emissiveStrength;
	if (mat.emissiveTextureSet >= 0)
	{
		const vec2 emissiveUV = mat.emissiveTextureSet == 0 ? uv0 : uv1;
		emissive *= SRGBtoLINEAR(texture(nonuniformEXT(emissiveMap[materialIndex]), emissiveUV)).rgb;
	}
	outputColor += emissive;

	return outputColor;
}

void main()
{
	const RtInstance rtInstance = rtInstanceBuffer.rtInstances[gl_InstanceCustomIndexEXT];
	payload.hitValue = rtInstance.kind == 0 ? shadeObjObject(rtInstance) : shadeGltfObject(rtInstance);
}
