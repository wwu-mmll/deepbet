from tinygrad import Device
from tinygrad.nn.state import safe_load


class LinkNet3d:
    def __init__(self, path):
        self.weights = {k.removeprefix('net.weights.'): v.to(Device.DEFAULT).float() for k, v in safe_load(path).items()}

    def realize(self):
        self.weights = {k: v.contiguous().realize() for k, v in self.weights.items()}
        return self

    def conv(self, x, name, stride=1, pad=0):
        return x.conv2d(self.weights[name + '.weight'], self.weights.get(name + '.bias'), stride=stride, padding=pad)

    def conv_transpose(self, x, name, stride, pad, outpad):
        return x.conv_transpose2d(self.weights[name + '.weight'], self.weights.get(name + '.bias'), stride=stride,
                                  padding=pad, output_padding=outpad)

    @staticmethod
    def norm(x, eps=1e-5):
        mean = x.mean(axis=(2, 3, 4), keepdim=True)
        var = ((x - mean) ** 2).mean(axis=(2, 3, 4), keepdim=True)
        return (x - mean) * (var + eps).rsqrt()

    def conv_norm_relu(self, x, name, stride=1, pad=0):
        return self.norm(self.conv(x, name, stride, pad)).relu()

    # per channel half: the full first conv output (16 x 128^3 fp32) would be exactly the 128 MiB WebGPU binding limit
    def stem(self, x):
        weight, bias = self.weights['init.0.weight'], self.weights.get('init.0.bias')
        groups = 2
        size = weight.shape[0] // groups
        outs = []
        for i in range(groups):
            part = slice(i * size, (i + 1) * size)
            y = x.conv2d(weight[part], None if bias is None else bias[part], stride=2, padding=3)
            outs.append(self.norm(y).relu().max_pool2d((3, 3, 3), stride=2, padding=1))
        return outs[0].cat(*outs[1:], dim=1)

    def block(self, x, prefix, down):
        residual = self.norm(self.conv(x, prefix + '.downsample.0', stride=2)) if down else x
        h = self.conv_norm_relu(x, prefix + '.double_conv.0', stride=2 if down else 1, pad=1)
        h = self.norm(self.conv(h, prefix + '.double_conv.3', pad=1))
        return (h + residual).relu()

    def up(self, x, prefix, stride, outpad):
        x = self.conv_norm_relu(x, prefix + '.conv1.0')
        x = self.norm(self.conv_transpose(x, prefix + '.tp_conv.0', stride, 1, outpad)).relu()
        return self.conv_norm_relu(x, prefix + '.conv2.0')

    def __call__(self, x):
        x_stem = self.stem(x)
        x_down0 = self.block(self.block(x_stem, 'down0.block1', False), 'down0.block2', False)
        x_down1 = self.block(self.block(x_down0, 'down1.block1', True), 'down1.block2', False)
        x_down2 = self.block(self.block(x_down1, 'down2.block1', True), 'down2.block2', False)
        x_down3 = self.block(self.block(x_down2, 'down3.block1', True), 'down3.block2', False)
        y = self.up(x_down3, 'up0', 2, 1) + x_down2
        y = self.up(y, 'up1', 2, 1) + x_down1
        y = self.up(y, 'up2', 2, 1) + x_down0
        y = self.up(y, 'up3', 1, 0) + x_stem
        y = self.norm(self.conv_transpose(y, 'tp_conv1.0', 2, 1, 1)).relu()
        y = self.conv_norm_relu(y, 'conv.0', pad=1)
        y = self.conv_transpose(y, 'tp_conv2', 2, 0, 0)
        return y.sigmoid()
