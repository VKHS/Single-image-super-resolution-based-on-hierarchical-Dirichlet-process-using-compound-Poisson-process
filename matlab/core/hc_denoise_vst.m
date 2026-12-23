function X = hc_denoise_vst(X, bank, s, forward, inverse, levels)
%HC_DENOISE_VST Denoising with any variance-stabilising transform and its inverse (function handles).
%   Two-state shrinkage of a decomposition with the learned bank; see hc_denoise for the usual transform.
if nargin < 6, levels = 2; end
[R0, C0] = size(X);
q = s ^ levels;
pr = mod(-R0, q); pc = mod(-C0, q);
Xp = X([1:R0, R0:-1:R0 - pr + 1], [1:C0, C0:-1:C0 - pc + 1]);
D = forward(Xp);
gains = cellfun(@(f) sum(f .^ 2), bank);
A = D;
removed = cell(levels, 1);
shapes = cell(levels, 1);
for lev = 1:levels
    shapes{lev} = size(A);
    B = hc_dwt2(A, bank, s);
    A = B{1, 1};
    Rm = cell(s, s);
    for i = 1:s
        for j = 1:s
            if i == 1 && j == 1, continue; end
            sn2 = gains(i) * gains(j) * gains(1) ^ (2 * (lev - 1));
            Rm{i, j} = B{i, j} - hc_two_state_shrink(B{i, j}, sn2);
        end
    end
    removed{lev} = Rm;
end
Z = zeros(size(A));
for lev = levels:-1:1
    Rm = removed{lev};
    Rm{1, 1} = Z;
    Z = hc_idwt2(Rm, bank, s, shapes{lev});
end
X = inverse(D - Z);
X = X(1:R0, 1:C0);
end
