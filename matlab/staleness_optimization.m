% STALENESS_OPTIMIZATION Minimize expected quadratic staleness under two
% real-time observations (t1 < t2) for a triangular event distribution.
%
% Compatible with MATLAB R2020a+.
% Authors: Melike Arslan, Leonardo Badia

clear; clc; close all;

% Ensure the script directory is on the path so triangular_pdf.m is found
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir)
    addpath(script_dir);
end

% Distribution parameters
a = 0.0;
b = 1.0;
c = 0.5;

% Initial guess inside (a, b)
t0 = [a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0];
init_penalty = compute_expected_penalty(t0, a, b, c);

% Optimization via Nelder-Mead simplex (fminsearch)
options = optimset('TolX', 1e-8, 'TolFun', 1e-10, 'MaxIter', 2000);
[t_opt, min_penalty] = fminsearch(@(t) compute_expected_penalty(t, a, b, c), t0, options);

t1_opt = t_opt(1);
t2_opt = t_opt(2);

% Display results
fprintf('Staleness Minimization Results (Triangular Distribution)\n');
fprintf('Parameters      : a=%.2f, b=%.2f, c=%.2f\n', a, b, c);
fprintf('Initial guess   : t1=%.6f, t2=%.6f, E[P]=%.8f\n', t0(1), t0(2), init_penalty);
fprintf('Optimal points  : t1*=%.6f, t2*=%.6f\n', t1_opt, t2_opt);
fprintf('Minimum penalty : E[P*]=%.8f\n', min_penalty);

% Plot PDF and optimal observation points
x_vals = linspace(a, b, 500);
y_vals = triangular_pdf(x_vals, a, b, c);

fig = figure('Position', [100, 100, 800, 480]);
plot(x_vals, y_vals, 'LineWidth', 2.2, 'Color', [0.12, 0.47, 0.71], ...
    'DisplayName', sprintf('Triangular PDF (a=%.1f, b=%.1f, c=%.1f)', a, b, c));
hold on;

xline(t1_opt, '--r', sprintf('t_1^* = %.4f', t1_opt), ...
    'LineWidth', 1.8, 'LabelVerticalAlignment', 'bottom', ...
    'DisplayName', sprintf('Optimal t_1^* = %.4f', t1_opt));
xline(t2_opt, '-.g', sprintf('t_2^* = %.4f', t2_opt), ...
    'LineWidth', 1.8, 'LabelVerticalAlignment', 'bottom', ...
    'DisplayName', sprintf('Optimal t_2^* = %.4f', t2_opt));

scatter([t1_opt, t2_opt], triangular_pdf([t1_opt, t2_opt], a, b, c), ...
    55, [0.84, 0.15, 0.16; 0.17, 0.63, 0.17], 'filled', 'HandleVisibility', 'off');

title('Staleness Minimization Under Two Real-Time Observations');
xlabel('Time x');
ylabel('Probability Density f(x)');
xlim([a, b]);
ylim([0, max(y_vals) * 1.15]);
grid on;
legend('Location', 'northeast');
hold off;

% Save figure to figures/ directory
if isempty(script_dir)
    figures_dir = fullfile('..', 'figures');
else
    figures_dir = fullfile(fileparts(script_dir), 'figures');
end
if ~exist(figures_dir, 'dir')
    mkdir(figures_dir);
end
out_file = fullfile(figures_dir, 'staleness_optimization_matlab.png');
saveas(fig, out_file);
fprintf('Saved figure to : %s\n', out_file);


function penalty = compute_expected_penalty(t, a, b, c)
% COMPUTE_EXPECTED_PENALTY Compute expected quadratic delay for t = [t1, t2].
    t1 = t(1);
    t2 = t(2);

    if ~(a < t1 && t1 < t2 && t2 < b)
        penalty = inf;
        return;
    end

    wp1 = c(c > a & c < t1);
    wp2 = c(c > t1 & c < t2);
    wp3 = c(c > t2 & c < b);

    p1 = integral(@(x) ((t1 - x) .^ 2) .* triangular_pdf(x, a, b, c), a, t1, 'Waypoints', wp1);
    p2 = integral(@(x) ((t2 - x) .^ 2) .* triangular_pdf(x, a, b, c), t1, t2, 'Waypoints', wp2);
    p3 = integral(@(x) ((b - x) .^ 2) .* triangular_pdf(x, a, b, c), t2, b, 'Waypoints', wp3);

    penalty = p1 + p2 + p3;
end
