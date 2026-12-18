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
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "gltf_mesh.h"

#include <array>
#include <fstream>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "tiny_gltf_v3.h"

#include "common/logger.h"
#include "common/numeric.h"

namespace vulkr
{

namespace
{

std::string toStdString(const tg3_str &str)
{
	return str.data ? std::string(str.data, str.len) : std::string();
}

bool isExtensionImplemented(const std::string &extension)
{
	// Extensions implemented by this loader; add to this list as support is added
	const std::array<const char *, 0> kImplementedExtensions{};
	for (const char *implemented : kImplementedExtensions)
	{
		if (extension == implemented)
		{
			return true;
		}
	}
	return false;
}

void logGltfErrors(const tg3_error_stack &errors, const std::string &path)
{
	for (uint32_t i = 0; i < errors.count; ++i)
	{
		const tg3_error_entry &entry = errors.entries[i];
		LOGE("glTF {} [{}]: {}", path, static_cast<int>(entry.code), entry.message ? entry.message : "(no message)");
	}
}

glm::mat4 getNodeMatrix(const tg3_node &node)
{
	if (node.has_matrix)
	{
		glm::mat4 matrix{ 1.0f };
		for (int32_t column = 0; column < 4; ++column)
		{
			for (int32_t row = 0; row < 4; ++row)
			{
				matrix[column][row] = static_cast<float>(node.matrix[column * 4 + row]);
			}
		}
		return matrix;
	}

	glm::mat4 matrix{ 1.0f };
	matrix = glm::translate(matrix, glm::vec3(static_cast<float>(node.translation[0]), static_cast<float>(node.translation[1]), static_cast<float>(node.translation[2])));

	const glm::quat rotation{ static_cast<float>(node.rotation[3]), static_cast<float>(node.rotation[0]), static_cast<float>(node.rotation[1]), static_cast<float>(node.rotation[2]) };
	matrix *= glm::mat4_cast(rotation);

	return glm::scale(matrix, glm::vec3(static_cast<float>(node.scale[0]), static_cast<float>(node.scale[1]), static_cast<float>(node.scale[2])));
}

/* Reads an accessor element by element so interleaved buffer views with a byte stride are handled as well. elementSize
   is the size of one accessor element (component count times component size) and is only used for tightly packed views */
template <typename T>
const T *getAccessorElement(const tg3_model &model, const tg3_accessor &accessor, size_t index, size_t elementSize = sizeof(T))
{
	const tg3_buffer_view &bufferView = model.buffer_views[accessor.buffer_view];
	const size_t stride = bufferView.byte_stride != 0 ? bufferView.byte_stride : elementSize;
	const unsigned char *data = model.buffers[bufferView.buffer].data.data + bufferView.byte_offset + accessor.byte_offset;
	return reinterpret_cast<const T *>(data + index * stride);
}

uint32_t readIndex(const tg3_model &model, const tg3_accessor &accessor, size_t index)
{
	switch (accessor.component_type)
	{
	case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
		return *getAccessorElement<unsigned char>(model, accessor, index);
	case TG3_COMPONENT_TYPE_UNSIGNED_SHORT:
		return *getAccessorElement<unsigned short>(model, accessor, index);
	case TG3_COMPONENT_TYPE_UNSIGNED_INT:
		return *getAccessorElement<unsigned int>(model, accessor, index);
	default:
		LOGEANDABORT("Unsupported glTF index component type {}", accessor.component_type);
	}
}

int32_t findAttribute(const tg3_primitive &primitive, const char *name)
{
	for (uint32_t i = 0; i < primitive.attributes_count; ++i)
	{
		if (tg3_str_equals_cstr(primitive.attributes[i].key, name))
		{
			return primitive.attributes[i].value;
		}
	}
	return -1;
}

/* The slot of the material's base colour texture in the bindless array, which is the index of the image it decodes from */
uint32_t getBaseColorTextureSlot(const tg3_model &model, int32_t materialIndex)
{
	if (materialIndex < 0 || static_cast<uint32_t>(materialIndex) >= model.materials_count)
	{
		return 0u;
	}

	const int32_t textureIndex = model.materials[materialIndex].pbr_metallic_roughness.base_color_texture.index;
	if (textureIndex < 0 || static_cast<uint32_t>(textureIndex) >= model.textures_count)
	{
		return 0u;
	}

	const int32_t imageIndex = model.textures[textureIndex].source;
	return imageIndex >= 0 ? to_u32_checked(imageIndex) : 0u;
}

void collectNode(const tg3_model &model, int32_t nodeIndex, const glm::mat4 &parentMatrix, MergedMeshGeometry &meshData)
{
	const tg3_node &node = model.nodes[nodeIndex];
	const glm::mat4 worldMatrix = parentMatrix * getNodeMatrix(node);

	if (node.mesh >= 0 && static_cast<uint32_t>(node.mesh) < model.meshes_count)
	{
		const tg3_mesh &mesh = model.meshes[node.mesh];
		for (uint32_t primitiveIndex = 0; primitiveIndex < mesh.primitives_count; ++primitiveIndex)
		{
			const tg3_primitive &primitive = mesh.primitives[primitiveIndex];

			// Only triangle lists with positions and an index buffer are supported for now
			if (primitive.mode != TG3_MODE_TRIANGLES)
			{
				LOGEANDABORT("glTF primitive mode {} is not supported; only triangle lists are supported", primitive.mode);
			}

			const int32_t positionAttribute = findAttribute(primitive, "POSITION");
			if (positionAttribute < 0 || primitive.indices < 0)
			{
				continue;
			}

			const tg3_accessor &positionAccessor = model.accessors[positionAttribute];
			const tg3_accessor &indexAccessor = model.accessors[primitive.indices];
			const tg3_accessor *texCoordAccessor{ nullptr };
			const int32_t texCoordAttribute = findAttribute(primitive, "TEXCOORD_0");
			if (texCoordAttribute >= 0)
			{
				texCoordAccessor = &model.accessors[texCoordAttribute];
			}

			const uint32_t textureIndex = getBaseColorTextureSlot(model, primitive.material);

			// One vertex per index entry, in the index buffer's winding; the vertex remap collapses the duplicates later.
			// Emitting per corner keeps the texture slot of each corner faithful to the primitive that produced it
			for (size_t index = 0; index < indexAccessor.count; ++index)
			{
				const uint32_t sourceVertex = readIndex(model, indexAccessor, index);

				// position is a vec3 of floats, so a tightly packed view advances 12 bytes per vertex
				const float *position = getAccessorElement<float>(model, positionAccessor, sourceVertex, sizeof(float) * 3u);
				const glm::vec3 localPosition{ position[0], position[1], position[2] };

				glm::vec2 texCoord{ 0.0f };
				if (texCoordAccessor != nullptr && sourceVertex < texCoordAccessor->count)
				{
					const float *texCoordValues = getAccessorElement<float>(model, *texCoordAccessor, sourceVertex, sizeof(float) * 2u);
					texCoord = glm::vec2(texCoordValues[0], texCoordValues[1]);
				}

				meshData.vertices.emplace_back(GltfVertex{
					.position = glm::vec3(worldMatrix * glm::vec4(localPosition, 1.0f)),
					.texCoord = texCoord,
					.textureIndex = textureIndex,
				});
				meshData.indices.emplace_back(to_u32_checked(meshData.vertices.size()) - 1u);
			}
		}
	}

	for (uint32_t i = 0; i < node.children_count; ++i)
	{
		collectNode(model, node.children[i], worldMatrix, meshData);
	}
}

/* Recentre the mesh on the origin and scale it to fit a unit cube so a fixed camera can frame it */
void normalizeMesh(MergedMeshGeometry &meshData)
{
	if (meshData.vertices.empty())
	{
		return;
	}

	glm::vec3 minimum{ meshData.vertices[0].position };
	glm::vec3 maximum{ meshData.vertices[0].position };
	for (const GltfVertex &vertex : meshData.vertices)
	{
		minimum = glm::min(minimum, vertex.position);
		maximum = glm::max(maximum, vertex.position);
	}

	const glm::vec3 center = (minimum + maximum) * 0.5f;
	const glm::vec3 extent = maximum - minimum;
	const float largestExtent = glm::max(extent.x, glm::max(extent.y, extent.z));
	const float scale = largestExtent > 0.0f ? 2.0f / largestExtent : 1.0f;

	for (GltfVertex &vertex : meshData.vertices)
	{
		vertex.position = (vertex.position - center) * scale;
	}
}

std::vector<unsigned char> readFile(const std::string &path)
{
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		LOGEANDABORT("Could not open glTF image file {}", path);
	}

	const std::streamsize size = file.tellg();
	file.seekg(0, std::ios::beg);
	std::vector<unsigned char> data(static_cast<size_t>(size));
	if (size > 0 && !file.read(reinterpret_cast<char *>(data.data()), size))
	{
		LOGEANDABORT("Could not read glTF image file {}", path);
	}
	return data;
}

std::vector<unsigned char> decodeBase64(const char *data, size_t length)
{
	auto decode = [](char c) -> int {
		if (c >= 'A' && c <= 'Z') return c - 'A';
		if (c >= 'a' && c <= 'z') return c - 'a' + 26;
		if (c >= '0' && c <= '9') return c - '0' + 52;
		if (c == '+') return 62;
		if (c == '/') return 63;
		return -1;
	};

	std::vector<unsigned char> out;
	out.reserve(length * 3u / 4u);
	int value = 0;
	int bits = -8;
	for (size_t i = 0; i < length; ++i)
	{
		if (data[i] == '=')
		{
			break;
		}
		const int digit = decode(data[i]);
		if (digit < 0)
		{
			continue;
		}
		value = (value << 6) | digit;
		bits += 6;
		if (bits >= 0)
		{
			out.push_back(static_cast<unsigned char>((value >> bits) & 0xff));
			bits -= 8;
		}
	}
	return out;
}

std::vector<unsigned char> getImageBytes(const tg3_model &model, const tg3_image &image, const std::string &baseDir)
{
	if (image.buffer_view >= 0 && static_cast<uint32_t>(image.buffer_view) < model.buffer_views_count)
	{
		const tg3_buffer_view &bufferView = model.buffer_views[image.buffer_view];
		const tg3_buffer &buffer = model.buffers[bufferView.buffer];
		const uint8_t *data = buffer.data.data + bufferView.byte_offset;
		return std::vector<unsigned char>(data, data + bufferView.byte_length);
	}

	const std::string uri = toStdString(image.uri);
	if (tg3_is_data_uri(uri.data(), static_cast<uint32_t>(uri.size())))
	{
		const size_t comma = uri.find(',');
		if (comma == std::string::npos)
		{
			LOGEANDABORT("Could not decode the data URI for glTF image {}", uri);
		}
		return decodeBase64(uri.data() + comma + 1, uri.size() - comma - 1);
	}

	return readFile(baseDir.empty() ? uri : baseDir + "/" + uri);
}

/* The images are decoded in the order the asset declares them, which is what the shader indexes */
std::vector<DecodedTexture> extractTextures(const tg3_model &model, const std::string &baseDir)
{
	std::vector<DecodedTexture> textures;
	textures.reserve(model.images_count);

	for (uint32_t i = 0; i < model.images_count; ++i)
	{
		const tg3_image &image = model.images[i];
		const std::vector<unsigned char> bytes = getImageBytes(model, image, baseDir);

		if (stbi_is_16_bit_from_memory(bytes.data(), static_cast<int>(bytes.size())))
		{
			LOGEANDABORT("The glTF image {} is 16-bit, only 8-bit RGB and RGBA are supported", toStdString(image.uri));
		}

		int width = 0;
		int height = 0;
		int channels = 0;
		unsigned char *pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels, 4);
		if (!pixels)
		{
			LOGEANDABORT("Could not decode the glTF image {}", toStdString(image.uri));
		}

		DecodedTexture texture;
		texture.width = static_cast<uint32_t>(width);
		texture.height = static_cast<uint32_t>(height);
		texture.pixels.assign(pixels, pixels + static_cast<size_t>(width) * height * 4u);
		stbi_image_free(pixels);

		textures.emplace_back(std::move(texture));
	}

	return textures;
}

} // namespace

MergedMeshAsset loadMergedMeshAsset(const std::string &filePath)
{
	tg3_model model{};
	tg3_error_stack errors;
	tg3_error_stack_init(&errors);
	tg3_parse_options options;
	tg3_parse_options_init(&options);
	options.validate_indices = 1;
	options.validate_ranges = 1;

	const tg3_error_code parseError = tg3_parse_file(&model, &errors, filePath.c_str(), static_cast<uint32_t>(filePath.size()), &options);
	if (parseError != TG3_OK)
	{
		logGltfErrors(errors, filePath);
		tg3_model_free(&model);
		tg3_error_stack_free(&errors);
		LOGEANDABORT("Failed to load the glTF asset {}", filePath);
	}

	for (uint32_t i = 0; i < model.extensions_used_count; ++i)
	{
		const std::string extension = toStdString(model.extensions_used[i]);
		if (!isExtensionImplemented(extension))
		{
			LOGW("glTF asset {} uses unimplemented extension {}; it will be ignored", filePath, extension);
		}
	}

	MergedMeshAsset asset;
	MergedMeshGeometry &meshData = asset.mesh;
	const int32_t sceneIndex = model.default_scene >= 0 ? model.default_scene : 0;
	if (model.scenes_count == 0 || static_cast<uint32_t>(sceneIndex) >= model.scenes_count)
	{
		tg3_model_free(&model);
		tg3_error_stack_free(&errors);
		LOGEANDABORT("The glTF asset {} does not define a scene", filePath);
	}

	const tg3_scene &scene = model.scenes[sceneIndex];
	for (uint32_t i = 0; i < scene.nodes_count; ++i)
	{
		collectNode(model, scene.nodes[i], glm::mat4(1.0f), meshData);
	}

	if (meshData.indices.empty())
	{
		tg3_model_free(&model);
		tg3_error_stack_free(&errors);
		LOGEANDABORT("The glTF asset {} does not contain any indexed triangles", filePath);
	}

	normalizeMesh(meshData);

	const size_t separator = filePath.find_last_of("/\\");
	const std::string baseDir = separator == std::string::npos ? std::string(".") : filePath.substr(0, separator);
	asset.textures = extractTextures(model, baseDir);

	LOGI("Loaded {} vertices, {} indices and {} textures from {}", meshData.vertices.size(), meshData.indices.size(),
		asset.textures.size(), filePath);

	tg3_model_free(&model);
	tg3_error_stack_free(&errors);

	return asset;
}

} // namespace vulkr
