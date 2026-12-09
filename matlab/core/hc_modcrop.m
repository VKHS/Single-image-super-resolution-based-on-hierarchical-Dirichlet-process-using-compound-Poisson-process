function y = hc_modcrop(x, s)
%HC_MODCROP Crop the bottom/right border to a multiple of s.
[R, C, ~] = size(x);
y = x(1:R - mod(R, s), 1:C - mod(C, s), :);
end
