function Y = hc_imresize(X, scale, method, antialias)
%HC_IMRESIZE MATLAB-compatible imresize of a 2-D double image without the Image Processing Toolbox.
if nargin < 3, method = 'bicubic'; end
if nargin < 4, antialias = true; end
[R, C] = size(X);
oR = ceil(R * scale - 1e-9); oC = ceil(C * scale - 1e-9);
Y = hc_resize_matrix(R, oR, scale, method, antialias) * X * hc_resize_matrix(C, oC, scale, method, antialias)';
end
