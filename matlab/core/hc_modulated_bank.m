function bank = hc_modulated_bank(h, scale)
%HC_MODULATED_BANK Analysis bank {h, g_1, ..} by modulating the scaling filter (modulated_bank).
%   For s = 2 the bank is {h, qmf(h)}, the quadrature mirror pair of the article.
h = h(:)';
L = numel(h);
n = (0:L-1) - (L - 1) / 2;
bank = {h};
for m = 1:floor((scale - 1) / 2)
    ang = 2 * pi * m * n / scale;
    bank{end + 1} = sqrt(2) * h .* cos(ang); %#ok<AGROW>
    bank{end + 1} = sqrt(2) * h .* sin(ang); %#ok<AGROW>
end
if mod(scale, 2) == 0
    if scale == 2
        bank{end + 1} = ((-1) .^ (0:L-1)) .* fliplr(h);
    else
        bank{end + 1} = h .* sin(pi * n);
    end
end
end
