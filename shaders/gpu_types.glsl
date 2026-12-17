#ifndef GPU_TYPES_GLSL
#define GPU_TYPES_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct Vertex
{
    vec3 position;
    int padding1;
    vec3 normal;
    int padding2;
    vec3 color;
    int padding3;
    vec2 textureCoordinate;
    vec2 padding4;
};

struct ObjInstance
{
	mat4 transform;           // Model transform
	mat4 transformIT;         // Transpose of the inverse of the model transformation
    uint64_t objIndex;        // Object index
    uint64_t textureOffset;   // Offset of texture
    uint64_t vertices;        // BufferDeviceAddress
    uint64_t indices;         // BufferDeviceAddress
    uint64_t materials;       // BufferDeviceAddress
    uint64_t materialIndices; // BufferDeviceAddress
};

struct GltfInstance
{
	mat4 transform;           // Model transform
    uint64_t modelIndex;      // Object model index
    uint64_t blank;
};

struct WaveFrontMaterial
{
    vec3  ambient;
    float shininess;
    vec3  diffuse;
    float ior;       // index of refraction
    vec3  specular;
    float dissolve;  // 1 == opaque; 0 == fully transparent
    vec3  transmittance;
    int   illum;     // illumination model (see http://www.fileformat.info/format/material/)
    vec3  emission;
    int   textureId;
};

struct Particle
{
	vec4 position; // xyz = position, w = mass
	vec4 velocity; // xyz = velocity, w = gradient texture position
};

const int LIGHT_TYPE_POINT = 0;
const int LIGHT_TYPE_DIRECTIONAL = 1;
const int LIGHT_TYPE_SPOT = 2;

const float PI = 3.14159265358979323846;
const float TAU = 2.0 * PI; // pi times two

// Must match directionalIntensityShaderScale in apps/main/main_app.h.
const float DIRECTIONAL_INTENSITY_SCALE = 0.01;
const float LIGHT_INTENSITY_EPSILON = 1e-6;
// Mirrors the ray-traced shadow path's ambient contribution until IBL exists.
const float SHADOW_OCCLUDED_ATTENUATION = 0.3;

struct LightData
{
    vec3 position; // used for point and spot light calculations
    float intensity;
    vec3 color;
    int type; // LIGHT_TYPE_*
    vec2 rotation; // Used for directional lights; represents horizontal (azimuth) and vertical (elevation) rotation in degrees
    vec2 lightSize; // x = point/spot emitter radius (world units), y = directional angular radius (radians)
    ivec4 shadowInfo; // x = point- or spot-light shadow slot, or -1 when the light is not shadowed
    vec3 direction; // Used for spot lights; direction the light travels
    float range; // Used for spot lights; distance cutoff, <= 0 means unlimited
    vec2 coneCos; // Used for spot lights; x = cos(innerAngle), y = cos(outerAngle)
    uint64_t iesProfileAddress; // Buffer device address of the spot's IES photometric LUT, 0 when unused
};

struct GltfMaterial
{
	vec4 baseColorFactor;
	vec4 emissiveFactor;
	vec4 diffuseFactor;
	vec4 specularFactor;
	float workflow;
	int baseColorTextureSet;
	int physicalDescriptorTextureSet;
	int normalTextureSet;	
	int occlusionTextureSet;
	int emissiveTextureSet;
	float metallicFactor;	
	float roughnessFactor;	
	float alphaMask;	
	float alphaMaskCutoff;
	float emissiveStrength;
	float normalScale;
};


#endif // GPU_TYPES_GLSL
