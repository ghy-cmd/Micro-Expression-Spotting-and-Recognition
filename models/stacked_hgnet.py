"""
StackedHGNet 模型实现
基于Hourglass网络的堆叠式人脸关键点检测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Hourglass(nn.Module):
    def __init__(self, n, f, increase=0, up_mode='nearest',
                 add_coord=False, first_one=False, x_dim=64, y_dim=64):
        """
        初始化Hourglass网络。

        参数:
        n -- Hourglass网络的层数
        f -- 基础特征通道数
        increase -- 每层递增的特征通道数（默认为0，不递增）
        up_mode -- 上采样模式（默认为'nearest'）
        add_coord -- 是否添加坐标信息到输入（默认为False）
        first_one -- 是否是第一个Hourglass模块（默认为False）
        x_dim -- 输入的x维度大小（默认为64）
        y_dim -- 输入的y维度大小（默认为64）
        """
        super(Hourglass, self).__init__()
        nf = f + increase

        Block = ResBlock

        if add_coord:
            # 使用CoordConvTh层替换普通卷积层，增加坐标位置信息
            self.coordconv = CoordConvTh(x_dim=x_dim, y_dim=y_dim,
                                        with_r=True, with_boundary=True,
                                        relu=False, bn=False,
                                        in_channels=f, out_channels=f,
                                        first_one=first_one,
                                        kernel_size=1,
                                        stride=1, padding=0)
        else:
            self.coordconv = None
        # 上分支的第一个残差块
        self.up1 = Block(f, f)

        # 下分支的最大池化层
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 下分支的第一个残差块
        self.low1 = Block(f, nf)
        self.n = n
        # 递归的Hourglass模块或一个残差块（当n为1时）
        if self.n > 1:
            self.low2 = Hourglass(n=n - 1, f=nf, increase=increase, up_mode=up_mode, add_coord=False)
        else:
            self.low2 = Block(nf, nf)
        # 下分支的最后一个残差块
        self.low3 = Block(nf, f)
        # 上采样层
        self.up2 = nn.Upsample(scale_factor=2, mode=up_mode)

    def forward(self, x, heatmap=None):
        if self.coordconv is not None:
            x = self.coordconv(x, heatmap)
        up1 = self.up1(x)
        pool1 = self.pool1(x)
        low1 = self.low1(pool1)
        low2 = self.low2(low1)
        low3 = self.low3(low2)
        up2 = self.up2(low3)
        return up1 + up2

class ResBlock(nn.Module):
    """
    实现一个残差块（Residual Block），该块包含三个卷积层和一个捷径连接（skip connection）。
    残差块主要用于深度神经网络中，以缓解梯度消失问题并改善网络的训练效果。
    
    参数:
    - inp_dim: 输入的特征维度
    - out_dim: 输出的特征维度
    - mid_dim: 中间层的特征维度，默认为输出维度的一半
    """
    
    def __init__(self, inp_dim, out_dim, mid_dim=None):
        super(ResBlock, self).__init__()
        if mid_dim is None:
            mid_dim = out_dim // 2  # 如果未指定中间维度，则设置为输出维度的一半
        self.relu = nn.ReLU()  # 使用ReLU激活函数
        self.bn1 = nn.BatchNorm2d(inp_dim)  # 第一个批归一化层，作用于输入特征
        self.conv1 = ConvBlock(inp_dim, mid_dim, 1, relu=False)  # 第一个卷积块，减少特征维度
        self.bn2 = nn.BatchNorm2d(mid_dim)  # 第二个批归一化层，作用于中间维度特征
        self.conv2 = ConvBlock(mid_dim, mid_dim, 3, relu=False)  # 第二个卷积块，保持中间维度
        self.bn3 = nn.BatchNorm2d(mid_dim)  # 第三个批归一化层，作用于中间维度特征
        self.conv3 = ConvBlock(mid_dim, out_dim, 1, relu=False)  # 第三个卷积块，增加特征维度到输出维度
        self.skip_layer = ConvBlock(inp_dim, out_dim, 1, relu=False)  # 捷径层，用于调整输入特征维度以匹配输出
        if inp_dim == out_dim:
            self.need_skip = False  # 如果输入输出维度相同，则不需要捷径层
        else:
            self.need_skip = True  # 如果输入输出维度不同，则需要捷径层进行维度调整

    def forward(self, x):
        if self.need_skip:
            residual = self.skip_layer(x)
        else:
            residual = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)
        out += residual
        return out

class ConvBlock(nn.Module):
    """
    卷积块类，包含卷积层、批量归一化层和ReLU激活层的组合。
    
    参数:
    - inp_dim (int): 输入通道数。
    - out_dim (int): 输出通道数。
    - kernel_size (int, optional): 卷积核大小，默认为3。
    - stride (int, optional): 步长，默认为1。
    - bn (bool, optional): 是否包含批量归一化层，默认为False。
    - relu (bool, optional): 是否包含ReLU激活层，默认为True。
    - groups (int, optional): 分组卷积的组数，默认为1。
    """
    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True, groups=1):
        super(ConvBlock, self).__init__()
        self.inp_dim = inp_dim
        # 初始化卷积层，使用同态padding保持输入输出尺寸相同
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size,
                              stride, padding=(kernel_size - 1) // 2, groups=groups, bias=True)
        self.relu = None
        self.bn = None
        # 根据参数relu决定是否初始化ReLU激活层
        if relu:
            self.relu = nn.ReLU()
        # 根据参数bn决定是否初始化批量归一化层
        if bn:
            self.bn = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class E2HTransform(nn.Module):
    def __init__(self, edge_info, num_points, num_edges):
        """
        初始化函数，构建边缘与关键点之间的关系矩阵，并为关键点未被边缘覆盖的情况添加偏置。

        :param edge_info: 边缘信息列表，每个元素包含一个布尔值表示边缘是否闭合，和一个关键点索引列表。
        :param num_points: 关键点的数量。
        :param num_edges: 边缘的数量。
        """
        super().__init__()

        # 初始化边缘到关键点的关系矩阵，大小为关键点数乘以边缘数。
        e2h_matrix = np.zeros([num_points, num_edges])
        for edge_id, isclosed_indices in enumerate(edge_info):
            is_closed, indices = isclosed_indices
            for point_id in indices:
                e2h_matrix[point_id, edge_id] = 1
        e2h_matrix = torch.from_numpy(e2h_matrix).float()

        # 将关系矩阵注册为模型的缓冲区权重。
        # pn x en x 1 x 1.
        self.register_buffer('weight', e2h_matrix.view(
            e2h_matrix.size(0), e2h_matrix.size(1), 1, 1))

        # 一些关键点可能没有被任何边缘覆盖，在这些情况下，我们需要在它们的热图权重上添加一个常数偏置。
        bias = ((e2h_matrix @ torch.ones(e2h_matrix.size(1)).to(
            e2h_matrix)) < 0.5).to(e2h_matrix)
        # pn x 1.
        self.register_buffer('bias', bias)

    def forward(self, edgemaps):
        # input: batch_size x en x hw x hh.
        # output: batch_size x pn x hw x hh.
        return F.conv2d(edgemaps, weight=self.weight, bias=self.bias)

class AddCoordsTh(nn.Module):
    def __init__(self, x_dim, y_dim, with_r=False, with_boundary=False):
        super(AddCoordsTh, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.with_r = with_r
        self.with_boundary = with_boundary

    def forward(self, input_tensor, heatmap=None):
        """
        网络的前向传播函数。
        
        参数:
        - input_tensor: 输入张量，形状为 (batch, c, x_dim, y_dim)。
        - heatmap: 可选参数，热力图张量，用于边界检测。

        返回值:
        - 经过输入张量和位置信息（以及边界信息）融合后的张量。
        """
        # 获取batch size
        batch_size_tensor = input_tensor.shape[0]

        # 创建包含y维度的ones张量
        xx_ones = torch.ones([1, self.y_dim], dtype=torch.int32).to(input_tensor) #(1, self.y_dim)
        xx_ones = xx_ones.unsqueeze(-1) #(1, self.y_dim, 1)

        # 创建包含x维度范围的张量
        xx_range = torch.arange(self.x_dim, dtype=torch.int32).unsqueeze(0).to(input_tensor) # (1,self.x_dim)
        xx_range = xx_range.unsqueeze(1) #(1, 1, self.x_dim)

        # 生成xx_channel张量，表示x轴的坐标信息
        xx_channel = torch.matmul(xx_ones.float(), xx_range.float()) #(1, self.y_dim, self.x_dim)
        xx_channel = xx_channel.unsqueeze(-1) #(1, self.y_dim, self.x_dim, 1)

        # 创建包含x维度的ones张量
        yy_ones = torch.ones([1, self.x_dim], dtype=torch.int32).to(input_tensor) #(1, self.x_dim)
        yy_ones = yy_ones.unsqueeze(1) #(1, 1, self.x_dim)

        # 创建包含y维度范围的张量
        yy_range = torch.arange(self.y_dim, dtype=torch.int32).unsqueeze(0).to(input_tensor) #(1, self.y_dim)
        yy_range = yy_range.unsqueeze(-1) #(1, self.y_dim, 1)

        # 生成yy_channel张量，表示y轴的坐标信息
        yy_channel = torch.matmul(yy_range.float(), yy_ones.float()) #(1, self.y_dim, self.x_dim)
        yy_channel = yy_channel.unsqueeze(-1) #(1, self.y_dim, self.x_dim, 1)

        # 调整xx_channel和yy_channel的维度顺序
        xx_channel = xx_channel.permute(0, 3, 2, 1) #(1, 1, self.x_dim, self.y_dim)
        yy_channel = yy_channel.permute(0, 3, 2, 1) #(1, 1, self.x_dim, self.y_dim)

        # 归一化xx_channel和yy_channel到范围[-1, 1]
        xx_channel = xx_channel / (self.x_dim - 1)
        yy_channel = yy_channel / (self.y_dim - 1)
        xx_channel = xx_channel * 2 - 1
        yy_channel = yy_channel * 2 - 1

        # 复制xx_channel和yy_channel以匹配batch size
        xx_channel = xx_channel.repeat(batch_size_tensor, 1, 1, 1)
        yy_channel = yy_channel.repeat(batch_size_tensor, 1, 1, 1)

        # 如果启用边界检测并且heatmap不为空，则处理边界信息
        if self.with_boundary and heatmap is not None:
            # 获取边界通道并进行clamp操作限制值在[0.0, 1.0]之间
            boundary_channel = torch.clamp(heatmap[:, -1:, :, :], 0.0, 1.0)

            # 创建全零张量
            zero_tensor = torch.zeros_like(xx_channel).to(xx_channel)
            # 根据边界通道筛选xx_channel和yy_channel，保留边界内的坐标信息
            xx_boundary_channel = torch.where(boundary_channel > 0.05, xx_channel, zero_tensor)
            yy_boundary_channel = torch.where(boundary_channel > 0.05, yy_channel, zero_tensor)

        # 将输入张量和坐标信息张量（xx_channel和yy_channel）沿着通道维度合并torch.Size([2, 258, 64, 64])
        ret = torch.cat([input_tensor, xx_channel, yy_channel], dim=1) #(batch_size, channels + 1 + 1, height, width)

        # 如果启用半径信息计算
        if self.with_r:
            # 计算每个点到中心点的距离，然后归一化
            rr = torch.sqrt(torch.pow(xx_channel, 2) + torch.pow(yy_channel, 2))
            rr = rr / torch.max(rr)
            # 将半径信息rr与之前的张量沿着通道维度合并torch.Size([2, 259, 64, 64])
            ret = torch.cat([ret, rr], dim=1)

        # 如果启用边界检测并且heatmap不为空，则将边界信息与之前的张量沿着通道维度合并
        if self.with_boundary and heatmap is not None:
            ret = torch.cat([ret, xx_boundary_channel, yy_boundary_channel], dim=1)

        # 返回最终的张量
        return ret

class CoordConvTh(nn.Module):
    """
    带坐标信息的卷积层类

    该类通过在输入特征图中添加坐标信息，增强模型对绝对位置的感知能力。可以选
    择是否添加边界信息，以及是否对输出应用ReLU激活函数和批量归一化。

    参数:
    - x_dim: int, x坐标的维度
    - y_dim: int, y坐标的维度
    - with_r: bool, 是否添加极坐标r（距离）
    - with_boundary: bool, 是否添加边界坐标信息
    - in_channels: int, 输入通道数（不包含坐标信息）
    - out_channels: int, 输出通道数
    - first_one: bool, 默认False。若为True，则不添加边界信息
    - relu: bool, 默认False。若为True，则在卷积后添加ReLU激活函数
    - bn: bool, 默认False。若为True，则在卷积后添加批量归一化层
    - *args, **kwargs: 其他参数，传递给nn.Conv2d

    属性:
    - addcoords: AddCoordsTh实例，用于添加坐标信息
    - conv: nn.Conv2d实例，执行卷积操作
    - relu: nn.ReLU实例或None，用于激活输出
    - bn: nn.BatchNorm2d实例或None，用于批量归一化输出
    - with_boundary: 保存with_boundary参数值
    - first_one: 保存first_one参数值
    """

    def __init__(self, x_dim, y_dim, with_r, with_boundary,
                 in_channels, out_channels, first_one=False, relu=False, bn=False, *args, **kwargs):
        super(CoordConvTh, self).__init__()
        # 初始化坐标添加层
        self.addcoords = AddCoordsTh(x_dim=x_dim, y_dim=y_dim, with_r=with_r,
                                    with_boundary=with_boundary)
        # 根据配置更新输入通道数，以包含坐标信息
        in_channels += 2
        if with_r:
            in_channels += 1
        if with_boundary and not first_one:
            in_channels += 2
        # 初始化卷积层
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, *args, **kwargs)
        # 根据配置初始化ReLU和批量归一化层
        self.relu = nn.ReLU() if relu else None
        self.bn = nn.BatchNorm2d(out_channels) if bn else None

        # 保存边界信息配置和first_one配置
        self.with_boundary = with_boundary
        self.first_one = first_one


    def forward(self, input_tensor, heatmap=None):
        """
        模型的前向传播函数。

        参数:
        - input_tensor: 输入张量，包含特征信息。
        - heatmap: 可选参数，边界信息，当with_boundary为True且不是第一个模块时必须提供。

        返回:
        - 经过坐标添加、卷积、批量归一化（可选）和激活（可选）后的输出张量。

        注释:
        - with_boundary和first_one属性用于控制是否使用边界信息。
        - addcoords函数用于将坐标和可能的边界信息添加到输入张量上。
        - conv执行卷积操作。
        - 如果初始化时选择了批量归一化（bn），则应用批量归一化。
        - 如果初始化时选择了激活函数（relu），则应用激活函数。
        """
        # 确保当模型需要边界信息且不是第一个模块时，heatmap必须被提供
        assert (self.with_boundary and not self.first_one) == (heatmap is not None)
        # 将坐标和可能的边界信息添加到输入张量上
        ret = self.addcoords(input_tensor, heatmap)#torch.Size([2, 259, 64, 64])
        # 执行卷积操作
        ret = self.conv(ret)#torch.Size([2, 256, 64, 64])
        # 如果初始化时选择了批量归一化，则应用批量归一化
        if self.bn is not None:
            ret = self.bn(ret)
        # 如果初始化时选择了激活函数，则应用激活函数
        if self.relu is not None:
            ret = self.relu(ret)

        return ret

class decoder_default:
    def __init__(self, weight=1, use_weight_map=False):
        self.weight = weight
        self.use_weight_map = use_weight_map

    def _make_grid(self, h, w):
        yy, xx = torch.meshgrid(
            torch.arange(h).float() / (h - 1) * 2 - 1,
            torch.arange(w).float() / (w - 1) * 2 - 1)
        return yy, xx

    def get_coords_from_heatmap(self, heatmap):
        """
            inputs:
            - heatmap: batch x npoints x h x w

            outputs:
            - coords: batch x npoints x 2 (x,y), [-1, +1]
            - radius_sq: batch x npoints
        """
        batch, npoints, h, w = heatmap.shape
        if self.use_weight_map:
            heatmap = heatmap * self.weight

        yy, xx = self._make_grid(h, w)
        yy = yy.view(1, 1, h, w).to(heatmap)
        xx = xx.view(1, 1, h, w).to(heatmap)

        heatmap_sum = torch.clamp(heatmap.sum([2, 3]), min=1e-6)

        yy_coord = (yy * heatmap).sum([2, 3]) / heatmap_sum  # batch x npoints
        xx_coord = (xx * heatmap).sum([2, 3]) / heatmap_sum  # batch x npoints
        coords = torch.stack([xx_coord, yy_coord], dim=-1)

        return coords

class Activation(nn.Module):
    def __init__(self, kind: str = 'relu', channel=None):
        """
        初始化自定义层
        
        参数:
            kind (str): 指定激活和标准化类型
            channel (int): 输入数据的通道数
        """
        super().__init__()
        self.kind = kind

        # 分离标准化和激活类型
        if '+' in kind:
            norm_str, act_str = kind.split('+')
        else:
            norm_str, act_str = 'none', kind

        # 初始化标准化函数
        self.norm_fn = {
            'in': F.instance_norm,
            'bn': nn.BatchNorm2d(channel),
            'bn_noaffine': nn.BatchNorm2d(channel, affine=False, track_running_stats=True),
            'none': None
        }[norm_str]

        # 初始化激活函数
        self.act_fn = {
            'relu': F.relu,
            'softplus': nn.Softplus(),
            'exp': torch.exp,
            'sigmoid': torch.sigmoid,
            'tanh': torch.tanh,
            'none': None
        }[act_str]

        self.channel = channel

    def forward(self, x):
        if self.norm_fn is not None:
            x = self.norm_fn(x)
        if self.act_fn is not None:
            x = self.act_fn(x)
        return x

    def extra_repr(self):
        return f'kind={self.kind}, channel={self.channel}'

def get_decoder(decoder_type='default'):
    if decoder_type == 'default':
        decoder = decoder_default()
    else:
        raise NotImplementedError
    return decoder

class StackedHGNet(nn.Module):
    def __init__(self, width, height, use_AAM, classes_num, edge_info,
             nstack=4, nlevels=4, in_channel=256, increase=0,
             add_coord=True, decoder_type='default'):
        """
        初始化StackedHGNetV1模型。

        参数:
        - config: 配置对象，包含模型的配置信息。
        - classes_num: 包含模型类别数量的列表，分别对应热图、边图和点图的数量。
        - edge_info: 描述边的信息，用于边到热图的转换。
        - nstack: Hourglass模块的堆叠数量。
        - nlevels: Hourglass模块的层数。
        - in_channel: 输入通道数。
        - increase: 每个Hourglass模块的通道增加量。
        - add_coord: 是否添加坐标信息到输入中。
        - decoder_type: 解码器的类型。

        返回:
        无返回值。
        """
        super(StackedHGNet, self).__init__()

        # 模型配置和解码器类型
        self.coder_type = decoder_type
        self.decoder = get_decoder(decoder_type=decoder_type)
        self.nstack = nstack
        self.add_coord = add_coord
        self.width = width
        self.height = height
        self.use_AAM = use_AAM

        # 类别数量
        self.num_heats = classes_num[0]

        # 初始化卷积块，根据是否添加坐标信息选择不同的卷积块
        if self.add_coord:
            convBlock = CoordConvTh(x_dim=self.width, y_dim=self.height,
                                    with_r=True, with_boundary=False,
                                    relu=True, bn=True,
                                    in_channels=3, out_channels=64,
                                    kernel_size=7,
                                    stride=2, padding=3)
        else:
            convBlock = ConvBlock(3, 64, 7, 2, bn=True, relu=True)

        # 最大池化层
        pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 定义残差块
        Block = ResBlock

        # 前处理层
        self.pre = nn.Sequential(
            convBlock,
            Block(64, 128),
            pool,
            Block(128, 128),
            Block(128, in_channel)
        )

        # 堆叠的Hourglass模块
        self.hgs = nn.ModuleList(
            [Hourglass(n=nlevels, f=in_channel, increase=increase, add_coord=self.add_coord, first_one=(_ == 0),
                    x_dim=int(self.width / self.nstack), y_dim=int(self.height / self.nstack))
            for _ in range(nstack)])

        # 特征处理模块
        self.features = nn.ModuleList([
            nn.Sequential(
                Block(in_channel, in_channel),
                ConvBlock(in_channel, in_channel, 1, bn=True, relu=True)
            ) for _ in range(nstack)])

        # 输出热图模块
        self.out_heatmaps = nn.ModuleList(
            [ConvBlock(in_channel, self.num_heats, 1, relu=False, bn=False)
            for _ in range(nstack)])

        # 如果配置中使用AAM，则初始化相关模块
        if self.use_AAM:
            self.num_edges = classes_num[1]
            self.num_points = classes_num[2]

            self.e2h_transform = E2HTransform(edge_info, self.num_points, self.num_edges)
            self.out_edgemaps = nn.ModuleList(
                [ConvBlock(in_channel, self.num_edges, 1, relu=False, bn=False)
                for _ in range(nstack)])
            self.out_pointmaps = nn.ModuleList(
                [ConvBlock(in_channel, self.num_points, 1, relu=False, bn=False)
                for _ in range(nstack)])
            self.merge_edgemaps = nn.ModuleList(
                [ConvBlock(self.num_edges, in_channel, 1, relu=False, bn=False)
                for _ in range(nstack - 1)])
            self.merge_pointmaps = nn.ModuleList(
                [ConvBlock(self.num_points, in_channel, 1, relu=False, bn=False)
                for _ in range(nstack - 1)])
            self.edgemap_act = Activation("sigmoid", self.num_edges)
            self.pointmap_act = Activation("sigmoid", self.num_points)

        # 特征、热图的合并模块
        self.merge_features = nn.ModuleList(
            [ConvBlock(in_channel, in_channel, 1, relu=False, bn=False)
            for _ in range(nstack - 1)])
        self.merge_heatmaps = nn.ModuleList(
            [ConvBlock(self.num_heats, in_channel, 1, relu=False, bn=False)
            for _ in range(nstack - 1)])

        # 模型的堆叠数量
        self.nstack = nstack

        # 热图激活函数
        self.heatmap_act = Activation("in+relu", self.num_heats)

        # 推理标志
        self.inference = False
        self.postprocess_layers=nn.Sequential(
            nn.AdaptiveMaxPool2d((8,8)),
            nn.Flatten(start_dim=-2, end_dim=-1),
            # nn.AdaptiveAvgPool1d(8),
            # nn.Flatten(start_dim=1)
            )

    def set_inference(self, inference):
        self.inference = inference

    def forward(self, x):
        """
        网络的前向传播函数.

        参数:
            x: 输入张量, 代表输入图像.

        返回:
            y: 包含所有阶段输出的列表, 包括关键点热力图和, 如果使用AAM, 则还包括点图和边图.
            fusionmaps: 所有阶段的融合热力图.
            landmarks: 最终阶段的关键点坐标.
        """
        # 对输入进行预处理
        x = self.pre(x)

        # 初始化用于存储输出的列表或变量
        y, fusionmaps = [], []
        heatmaps = None
        for i in range(self.nstack):
            # 通过第i个堆栈的小时钟网络
            hg = self.hgs[i](x, heatmap=heatmaps)#torch.Size([2, 256, 64, 64])
            # 提取特征
            feature = self.features[i](hg)

            # 生成原始热力图
            heatmaps0 = self.out_heatmaps[i](feature)
            # 激活热力图
            heatmaps = self.heatmap_act(heatmaps0)

            # 根据配置决定是否使用AAM
            if self.use_AAM:
                # 生成点图、边图并进行激活
                pointmaps0 = self.out_pointmaps[i](feature)
                pointmaps = self.pointmap_act(pointmaps0)
                edgemaps0 = self.out_edgemaps[i](feature)
                edgemaps = self.edgemap_act(edgemaps0)
                # 计算融合热力图
                mask = self.e2h_transform(edgemaps) * pointmaps
                fusion_heatmaps = mask * heatmaps
            else:
                fusion_heatmaps = heatmaps

            # 从热力图中提取关键点
            landmarks = self.decoder.get_coords_from_heatmap(fusion_heatmaps)

            # 如果不是最后一个堆栈, 对x进行更新以供下一个堆栈使用
            if i < self.nstack - 1:
                x = x + self.merge_features[i](feature) + \
                    self.merge_heatmaps[i](heatmaps)
                if self.use_AAM:
                    x += self.merge_pointmaps[i](pointmaps)
                    x += self.merge_edgemaps[i](edgemaps)

            # 将当前阶段的输出添加到列表中
            y.append(landmarks)
            if self.use_AAM:
                y.append(pointmaps)
                y.append(edgemaps)

            # 将当前阶段的融合热力图添加到列表中
            fusionmaps.append(fusion_heatmaps)
        # feature=self.postprocess_layers(feature)
        return y, fusionmaps, landmarks, feature
