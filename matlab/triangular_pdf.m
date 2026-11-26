function p = triangular_pdf(x, a, b, c)
% TRIANGULAR_PDF Probability density function of a triangular distribution.
%   p = TRIANGULAR_PDF(x, a, b, c) evaluates the triangular PDF on [a, b]
%   with mode c (a <= c <= b, a < b). Supports scalar, vector, or matrix x
%   using element-wise operations.
%
%   Authors: Melike Arslan, Leonardo Badia

    if ~(a < b && a <= c && c <= b)
        error('Parameters must satisfy a < b and a <= c <= b.');
    end

    p = zeros(size(x));

    if c > a
        left_idx = (x >= a) & (x < c);
        p(left_idx) = 2.0 .* (x(left_idx) - a) ./ ((b - a) .* (c - a));
    end

    peak_idx = (x == c);
    p(peak_idx) = 2.0 ./ (b - a);

    if b > c
        right_idx = (x > c) & (x <= b);
        p(right_idx) = 2.0 .* (b - x(right_idx)) ./ ((b - a) .* (b - c));
    end
end
