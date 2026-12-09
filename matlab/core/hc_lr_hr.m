function [X, Y] = hc_lr_hr(Y, s, kind)
%HC_LR_HR Benchmark protocol: crop the HR image to a multiple of s, degrade, round.
if nargin < 3, kind = 'ideal'; end
Y = hc_modcrop(double(Y), s);
X = hc_degrade(Y, s, kind);
end
