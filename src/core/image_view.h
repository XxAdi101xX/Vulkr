/* Copyright (c) 2020 Adithya Venkatarao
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

#pragma once

#include "common/vulkan_common.h"

namespace vulkr
{

class Device;
class Image;

class ImageView
{
public:
	ImageView(std::unique_ptr<Image> &&imageToMove, VkImageViewType viewType, VkImageCreateFlags aspectMask, VkFormat format = VK_FORMAT_UNDEFINED, uint32_t baseArrayLayer = 0u, uint32_t layerCount = 0u);
	// Non-owning view over an image owned elsewhere, used to expose individual array layers as framebuffer attachments.
	ImageView(const Image &imageToView, VkImageViewType viewType, VkImageCreateFlags aspectMask, VkFormat format = VK_FORMAT_UNDEFINED, uint32_t baseArrayLayer = 0u, uint32_t layerCount = 0u);
	~ImageView();

	ImageView(ImageView &&other) = delete;
	ImageView(ImageView &) = delete;
	ImageView &operator=(const ImageView &) = delete;
	ImageView &operator=(ImageView &&) = delete;

	const Image *getImage() const;

	const VkImageView &getHandle() const;

	VkFormat getFormat() const;

	VkImageSubresourceRange getSubresourceRange() const;

private:
	void initialize(VkImageViewType viewType, VkImageCreateFlags aspectMask, VkFormat format, uint32_t baseArrayLayer, uint32_t layerCount);

	VkImageView handle{ VK_NULL_HANDLE };

	Device &device;

	std::unique_ptr<Image> ownedImage;

	const Image *image{ nullptr };

	VkImageSubresourceRange subresourceRange{};
};

} // namespace vulkr