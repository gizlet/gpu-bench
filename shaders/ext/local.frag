#version 450
// Green becomes blue on the way from the first picture to the second one.
layout(input_attachment_index = 0, binding = 0) uniform subpassInput first;
layout(location = 1) out vec4 second;
void main() {
    second = subpassLoad(first).rbga;
}
