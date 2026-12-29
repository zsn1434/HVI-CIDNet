import torch
import torch.nn as nn
from net.HVI_transform import RGB_HVI
from net.transformer_utils import *
from net.LCA import *
from huggingface_hub import PyTorchModelHubMixin

class CIDNet(nn.Module, PyTorchModelHubMixin):
    def __init__(self, 
                 channels=[36, 36, 72, 144],
                 heads=[1, 2, 4, 8],
                 norm=False
        ):
        super(CIDNet, self).__init__()
        self._build_backbone(channels, heads, norm)
        self.trans = RGB_HVI()

    def _build_backbone(self, channels, heads, norm):
        """Build the default body separately from the shared HVI transform."""
        [ch1, ch2, ch3, ch4] = channels
        [head1, head2, head3, head4] = heads
        
        # HV_ways
        self.HVE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0,bias=False)
            )
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm = norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm = norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm = norm)
        
        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm = norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm = norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm = norm)
        self.HVD_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0,bias=False)
        )
        
        
        # I_ways
        self.IE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, 3, stride=1, padding=0,bias=False),
            )
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm = norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm = norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm = norm)
        
        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ID_block0 =  nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0,bias=False),
            )
        
        self.HV_LCA1 = HV_LCA(ch2, head2)
        self.HV_LCA2 = HV_LCA(ch3, head3)
        self.HV_LCA3 = HV_LCA(ch4, head4)
        self.HV_LCA4 = HV_LCA(ch4, head4)
        self.HV_LCA5 = HV_LCA(ch3, head3)
        self.HV_LCA6 = HV_LCA(ch2, head2)
        
        self.I_LCA1 = I_LCA(ch2, head2)
        self.I_LCA2 = I_LCA(ch3, head3)
        self.I_LCA3 = I_LCA(ch4, head4)
        self.I_LCA4 = I_LCA(ch4, head4)
        self.I_LCA5 = I_LCA(ch3, head3)
        self.I_LCA6 = I_LCA(ch2, head2)

    def encode_intensity_input(self, rgb, intensity):
        return self.IE_block0(intensity)

    def encode_hv_level2(self, hv, intensity, hvi):
        return self.HV_LCA2(hv, intensity)

    def decode_hv_level2(self, hv, intensity):
        return self.HV_LCA5(hv, intensity)

    def select_decoder_intensity(self, intensity, attended):
        # The original decoder passes the pre-attention tensor to ID_block2.
        return intensity

    def refine_decoder_intensity(self, intensity, hv):
        return intensity

    def upsample_decoder_hv(self, hv, skip, intensity, hvi):
        return self.HVD_block2(hv, skip)

    def condition_decoder_intensity(self, intensity, hv, context):
        return self.refine_decoder_intensity(intensity, hv)

    def output_color(self, output_hvi, hv_features):
        return self.trans.PHVIT(output_hvi)

    def refine_encoder_hv(self, hv, intensity, hvi, auxiliary):
        return hv

    def routing_context(self, hvi):
        return None

    def encode_hv_skip(self, hv, intensity, hvi, context, auxiliary):
        features = self.encode_hv_level2(hv, intensity, hvi)
        return self.refine_encoder_hv(features, intensity, hvi, auxiliary)

    def decode_intensity_with_context(self, intensity, attended, context):
        return self.select_decoder_intensity(intensity, attended)

    def input_features(self, rgb):
        hvi = self.trans.HVIT(rgb)
        return hvi, self.encode_intensity_input(rgb, hvi[:, 2:].to(rgb.dtype))

    def forward(self, x):
        return self.enhance(*self.input_features(x))

    def enhance(self, hvi, i_enc0, auxiliary=None, *, context=None):
        if context is None:
            context = self.routing_context(hvi)
        hv_0, hv_2, i_enc2 = self.half_encoder(hvi, i_enc0)
        i_jump0, hv_jump0 = i_enc0, hv_0
        v_jump1 = i_enc2
        hv_jump1 = hv_2
        hv_2 = self.refine_half(hv_2, i_enc2)
        i_enc2 = self.IE_block2(i_enc2)
        hv_2 = self.HVE_block2(hv_2)
        
        return self.decode_quarter(hv_2, i_enc2, hvi, context, auxiliary,
                                   (i_jump0, hv_jump0, v_jump1, hv_jump1))

    def half_encoder(self, hvi, i_enc0, *, modulate=None, hv_stem=None):
        i_enc1 = self.IE_block1(i_enc0)
        hv_0 = self.HVE_block0(hvi) if hv_stem is None else hv_stem
        hv_1 = self.HVE_block1(hv_0)

        i_enc2 = self.I_LCA1(i_enc1, hv_1)
        if modulate is not None:
            i_enc2 = modulate(i_enc1, i_enc2)
        hv_2 = self.HV_LCA1(hv_1, i_enc1)
        return hv_0, hv_2, i_enc2

    def refine_half(self, hv, intensity):
        return hv

    def exchange(self, hv, intensity, level):
        return hv, intensity

    def refine_residual(self, hvi, residual):
        return residual

    def bottleneck(self, hv_3, i_enc3, *, modulate=None):
        i_enc4 = self.I_LCA3(i_enc3, hv_3)
        if modulate is not None:
            i_enc4 = modulate(i_enc3, i_enc4)
        hv_4 = self.HV_LCA3(hv_3, i_enc3)

        i_dec4 = self.I_LCA4(i_enc4, hv_4)
        if modulate is not None:
            i_dec4 = modulate(i_enc4, i_dec4)
        hv_4 = self.HV_LCA4(hv_4, i_enc4)

        return self.exchange(hv_4, i_dec4, 3)

    def quarter_context(self, intensity, context, auxiliary):
        return context

    def decode_quarter(self, hv_2, i_enc2, hvi, context, auxiliary, skips):
        i_jump0, hv_jump0, v_jump1, hv_jump1 = skips
        i_enc3 = self.I_LCA2(i_enc2, hv_2)
        v_jump2 = i_enc3
        context = self.quarter_context(i_enc2, context, auxiliary)
        hv_jump2 = self.encode_hv_skip(hv_2, i_enc2, hvi, context, auxiliary)
        i_enc3 = self.IE_block3(i_enc2)
        hv_3 = self.HVE_block3(hv_2)
        
        hv_4, i_dec4 = self.bottleneck(hv_3, i_enc3)
        hv_3 = self.HVD_block3(hv_4, hv_jump2)
        i_dec3 = self.ID_block3(i_dec4, v_jump2)
        i_dec2 = self.decode_intensity_with_context(i_dec3, self.I_LCA5(i_dec3, hv_3), context)
        hv_2 = self.decode_hv_level2(hv_3, i_dec3)
        
        hv_2, i_dec2 = self.exchange(hv_2, i_dec2, 2)
        hv_2 = self.upsample_decoder_hv(hv_2, hv_jump1, i_dec3, hvi)
        i_dec2 = self.ID_block2(i_dec2, v_jump1)
        i_dec2 = self.condition_decoder_intensity(i_dec2, hv_2, context)
        
        i_dec1 = self.I_LCA6(i_dec2, hv_2)
        hv_1 = self.HV_LCA6(hv_2, i_dec2)
        
        i_dec1 = self.ID_block1(i_dec1, i_jump0)
        i_dec0 = self.ID_block0(i_dec1)
        hv_1 = self.HVD_block1(hv_1, hv_jump0)
        hv_0 = self.HVD_block0(hv_1)
        
        output_hvi = self.refine_residual(hvi, torch.cat([hv_0, i_dec0], dim=1)) + hvi
        output_rgb = self.output_color(output_hvi, hv_3)

        return output_rgb
    
    def HVIT(self,x):
        hvi = self.trans.HVIT(x)
        return hvi
    
    

