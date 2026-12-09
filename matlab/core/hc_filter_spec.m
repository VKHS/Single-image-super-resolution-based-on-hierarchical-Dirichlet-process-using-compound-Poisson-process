function spec = hc_filter_spec(scale, M)
%HC_FILTER_SPEC Geometry of the symmetric s-band scaling filter (see filters.py).
%   spec = hc_filter_spec(scale) uses M = 8 (x2, 16 taps), 12 (x3, 23 taps), 16 (x4).
%   Amplitude samples A = spec.D * c at w_k = pi k / M (k = 0..M-1).
%   spec.fixed_bins / spec.fixed_vals : bins held fixed (DC = sqrt(s), alias zeros), 1-based
%   spec.free                          : learned bins (1-based), the HDP-CPP sequence
if nargin < 2
    defaults = [0 8 12 16];
    if scale <= 4, M = defaults(scale); else, M = 4 * scale; end
end
spec.scale = scale;
spec.M = M;
spec.odd = mod(scale, 2) == 1;
if spec.odd, spec.length = 2 * M - 1; else, spec.length = 2 * M; end
spec.offset = (spec.length - scale) / 2;
spec.taps = (0:M-1) + 0.5 * (~spec.odd);
w = 2 * ones(1, M);
if spec.odd, w(1) = 1; end
spec.weights = w;
spec.grid = pi * (0:M-1)' / M;
spec.D = (ones(M, 1) * w) .* cos(spec.grid * spec.taps);
spec.Dinv = inv(spec.D);
fb = 0; fv = sqrt(scale);
for j = 1:floor(scale / 2)
    num = 2 * j * M;
    if mod(num, scale) == 0 && num / scale < M
        fb(end + 1) = num / scale; %#ok<AGROW>
        fv(end + 1) = 0; %#ok<AGROW>
    end
end
spec.fixed_bins = fb + 1;
spec.fixed_vals = fv;
spec.free = setdiff(1:M, spec.fixed_bins);
end
