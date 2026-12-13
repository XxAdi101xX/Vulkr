#ifndef PBR_GLSL
#define PBR_GLSL

#include "gpu_types.glsl"

// Shared glTF PBR implementation used by forward, deferred and ray tracing.
// Based on the Khronos glTF WebGL PBR sample (glTF-WebGL-PBR).
const float M_PI = 3.141592653589793;
const float c_MinRoughness = 0.04;
const float PBR_WORKFLOW_METALLIC_ROUGHNESS = 0.0;
const float PBR_WORKFLOW_SPECULAR_GLOSINESS = 1.0;
// Metallic-roughness with base colour textures that are already decoded to linear by the sampler (OBJ textures
// live in SRGB image views, unlike glTF textures which are UNORM and decoded in the shader).
const float PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES = 2.0;

// Encapsulate the various inputs used by the various functions in the shading equation
struct PBRInfo
{
	float NdotL;                  // cos angle between normal and light direction
	float NdotV;                  // cos angle between normal and view direction
	float NdotH;                  // cos angle between normal and half vector
	float LdotH;                  // cos angle between light direction and half vector
	float VdotH;                  // cos angle between view direction and half vector
	float perceptualRoughness;    // roughness value, as authored by the model creator (input to shader)
	float metalness;              // metallic value at the surface
	vec3 reflectance0;            // full reflectance color (normal incidence angle)
	vec3 reflectance90;           // reflectance color at grazing angle
	float alphaRoughness;         // roughness mapped to a more linear change in the roughness
	vec3 diffuseColor;            // color contribution from diffuse lighting
	vec3 specularColor;           // color contribution from specular lighting
};

// Basic Lambertian diffuse
vec3 pbrDiffuse(PBRInfo pbrInputs)
{
	return pbrInputs.diffuseColor / M_PI;
}

// Schlick approximation of the Fresnel reflectance term
vec3 pbrSpecularReflection(PBRInfo pbrInputs)
{
	return pbrInputs.reflectance0 + (pbrInputs.reflectance90 - pbrInputs.reflectance0) * pow(clamp(1.0 - pbrInputs.VdotH, 0.0, 1.0), 5.0);
}

// Smith geometric attenuation term
float pbrGeometricOcclusion(PBRInfo pbrInputs)
{
	const float NdotL = pbrInputs.NdotL;
	const float NdotV = pbrInputs.NdotV;
	const float r = pbrInputs.alphaRoughness;

	const float attenuationL = 2.0 * NdotL / (NdotL + sqrt(r * r + (1.0 - r * r) * (NdotL * NdotL)));
	const float attenuationV = 2.0 * NdotV / (NdotV + sqrt(r * r + (1.0 - r * r) * (NdotV * NdotV)));
	return attenuationL * attenuationV;
}

// Trowbridge-Reitz (GGX) microfacet distribution
float pbrMicrofacetDistribution(PBRInfo pbrInputs)
{
	const float roughnessSq = pbrInputs.alphaRoughness * pbrInputs.alphaRoughness;
	const float f = (pbrInputs.NdotH * roughnessSq - pbrInputs.NdotH) * pbrInputs.NdotH + 1.0;
	return roughnessSq / (M_PI * f * f);
}

// Gets the metallic factor from specular-glossiness workflow inputs
float pbrConvertMetallic(vec3 diffuse, vec3 specular, float maxSpecular)
{
	const float perceivedDiffuse = sqrt(0.299 * diffuse.r * diffuse.r + 0.587 * diffuse.g * diffuse.g + 0.114 * diffuse.b * diffuse.b);
	const float perceivedSpecular = sqrt(0.299 * specular.r * specular.r + 0.587 * specular.g * specular.g + 0.114 * specular.b * specular.b);
	if (perceivedSpecular < c_MinRoughness)
	{
		return 0.0;
	}

	const float a = c_MinRoughness;
	const float b = perceivedDiffuse * (1.0 - maxSpecular) / (1.0 - c_MinRoughness) + perceivedSpecular - 2.0 * c_MinRoughness;
	const float c = c_MinRoughness - perceivedSpecular;
	const float D = max(b * b - 4.0 * a * c, 0.0);
	return clamp((-b + sqrt(D)) / (2.0 * a), 0.0, 1.0);
}

// Trowbridge-Reitz (GGX) Normal Distribution Function (NDF)
float D_TrowbridgeReitzGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = 3.14159265 * denom * denom;
    return a2 / denom;
}

// Geometry shadowing term (Schlick-GGX approximation)
float G_SchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    float denom = NdotV * (1.0 - k) + k;
    return NdotV / denom;
}

// Smith geometry attenuation function combining light and view terms
float G_Smith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float ggx1 = G_SchlickGGX(NdotV, roughness);
    float ggx2 = G_SchlickGGX(NdotL, roughness);
    return ggx1 * ggx2;
}

// Fresnel reflectance term using Schlick's approximation
vec3 F_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);
}

// Cook-Torrance specular microfacet BRDF implementation
vec3 computeSpecularCookTorrance(WaveFrontMaterial mat, vec3 viewDir, vec3 lightDir, vec3 normal) {
    if (mat.illum < 2) {
        return vec3(0.0);
    }

    vec3 V = normalize(-viewDir);
    vec3 L = normalize(lightDir);
    vec3 N = normalize(normal);
    vec3 H = normalize(V + L);

    // Map shininess [4,256] to roughness [1.0, 0.05]
    float roughness = clamp(1.0 - (mat.shininess - 4.0) / 252.0, 0.05, 1.0);

    vec3 F0 = mat.specular;

    float D = D_TrowbridgeReitzGGX(N, H, roughness);
    float G = G_Smith(N, V, L, roughness);
    vec3 F = F_Schlick(max(dot(H, V), 0.0), F0);

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);

    vec3 numerator = D * G * F;
    float denominator = 4.0 * NdotV * NdotL + 0.001; // prevent division by zero

    vec3 specular = numerator / denominator;

    return specular * NdotL;
}

// Blinn-Phong specular BRDF component
vec3 computeSpecularBlinnPhong(WaveFrontMaterial mat, vec3 viewDir, vec3 lightDir, vec3 normal)
{
    if (mat.illum < 2)
    {
        return vec3(0);
    }

    const float kPi        = 3.14159265;
    const float kShininess = max(mat.shininess, 4.0);

    // Specular
    const float kEnergyConservation = (2.0 + kShininess) / (2.0 * kPi);
    vec3        V                   = normalize(-viewDir);
    vec3        R                   = reflect(-lightDir, normal);
    float       specular            = kEnergyConservation * pow(max(dot(V, R), 0.0), kShininess);

    return vec3(mat.specular * specular);
}

// Lambertian diffuse BRDF component 
vec3 computeDiffuseLambertian(WaveFrontMaterial mat, vec3 lightDir, vec3 normal)
{
    // Lambertian BRDF
    float dotNL = max(dot(normal, lightDir), 0.0);
    vec3  c     = mat.diffuse * dotNL;

    if (mat.illum >= 1)
    {
        c += mat.ambient;
    }
    return c;
}


#endif // PBR_GLSL
