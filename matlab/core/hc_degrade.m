function X = hc_degrade(Y, s, kind, rounding)
%HC_DEGRADE HR -> LR: 'ideal' (ideal LPF at pi/s + decimation) or 'bicubic' (imresize), rounded to 8 bits.
if nargin < 3, kind = 'ideal'; end
if nargin < 4, rounding = true; end
if strcmp(kind, 'ideal')
    X = hc_ideal_degrade(Y, s);
else
    X = hc_imresize(Y, 1 / s, 'bicubic', true);
end
if rounding, X = hc_quantize(X); end
end
