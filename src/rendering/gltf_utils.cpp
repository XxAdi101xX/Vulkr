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

#include "gltf_utils.h"

#include "common/logger.h"

#include <fstream>

namespace vulkr::gltf
{

std::string toStdString(const tg3_str &str)
{
	return str.data ? std::string(str.data, str.len) : std::string();
}

bool isExtensionImplemented(std::string_view extension, std::span<const std::string_view> implementedExtensions)
{
	for (const std::string_view implemented : implementedExtensions)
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

std::vector<uint8_t> readFile(const std::string &path)
{
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		LOGEANDABORT("Could not open glTF image file {}", path);
	}

	const std::streamsize size = file.tellg();
	file.seekg(0, std::ios::beg);
	std::vector<uint8_t> data(static_cast<size_t>(size));
	if (size > 0 && !file.read(reinterpret_cast<char *>(data.data()), size))
	{
		LOGEANDABORT("Could not read glTF image file {}", path);
	}
	return data;
}

std::vector<uint8_t> decodeBase64(const char *data, size_t length)
{
	auto decode = [](char c) -> int {
		if (c >= 'A' && c <= 'Z') return c - 'A';
		if (c >= 'a' && c <= 'z') return c - 'a' + 26;
		if (c >= '0' && c <= '9') return c - '0' + 52;
		if (c == '+') return 62;
		if (c == '/') return 63;
		return -1;
	};

	std::vector<uint8_t> out;
	out.reserve(length * 3u / 4u);
	int value = 0;
	int bits = -8;
	for (size_t i = 0; i < length; ++i)
	{
		const char c = data[i];
		if (c == '=')
		{
			break;
		}
		const int digit = decode(c);
		if (digit < 0)
		{
			continue;
		}
		value = (value << 6) | digit;
		bits += 6;
		if (bits >= 0)
		{
			out.push_back(static_cast<uint8_t>((value >> bits) & 0xff));
			bits -= 8;
		}
	}
	return out;
}

} // namespace vulkr::gltf
