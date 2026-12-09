function X = hc_idwt2(B, bank, scale, shape)
%HC_IDWT2 Transpose of hc_dwt2; empty cells are zero bands.
R = shape(1); C = shape(2);
X = zeros(R, C);
nb = numel(bank);
for j = 1:nb
    P = zeros(R, C / scale);
    any_band = false;
    for i = 1:nb
        if ~isempty(B{i, j})
            P = P + hc_analysis_matrix(bank{i}, R, scale)' * B{i, j};
            any_band = true;
        end
    end
    if any_band
        X = X + full(P * hc_analysis_matrix(bank{j}, C, scale));
    end
end
end
