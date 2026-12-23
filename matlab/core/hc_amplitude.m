function a = hc_amplitude(method, omega, s, varargin)
%HC_AMPLITUDE Normalised amplitude of an up-scaler or of a degradation at the frequencies omega.
%   hc_amplitude('ideal' | 'bicubic' | 'lanczos3', omega, s)      interpolation kernels stretched by s
%   hc_amplitude('filter', omega, s, spec, c)                      LL path of a half filter c
%   hc_amplitude('bicubic-degradation', omega, s)                  antialiased cubic reduction (imresize)
switch method
    case 'ideal'
        a = double(omega < pi / s - 1e-12);
    case 'filter'
        spec = varargin{1}; c = varargin{2};
        a = (cos(omega(:) * spec.taps) * (spec.weights(:) .* c(:)))' / sqrt(spec.scale);
    otherwise
        lanczos = strncmp(method, 'lanczos3', 8);
        r = ceil((2 + lanczos) * s) + 1;
        m = -r:r; t = m + 0.5 * (mod(s, 2) == 0);
        if lanczos, w = lanczos3(t / s); else, w = cubic(t / s); end
        if strcmp(method, 'bicubic-degradation')
            w = w / sum(w);
        else
            for p = 0:s - 1, q = mod(m, s) == p; w(q) = w(q) / (s * sum(w(q))); end
        end
        a = (cos(omega(:) * t) * w(:))';
end
end

function f = cubic(x)
x = abs(x);
f = (1.5 * x .^ 3 - 2.5 * x .^ 2 + 1) .* (x <= 1) + (-0.5 * x .^ 3 + 2.5 * x .^ 2 - 4 * x + 2) .* (x > 1 & x <= 2);
end

function f = lanczos3(x)
f = (sin(pi * x) .* sin(pi * x / 3) + eps) ./ (pi ^ 2 * x .^ 2 / 3 + eps) .* (abs(x) < 3);
end
