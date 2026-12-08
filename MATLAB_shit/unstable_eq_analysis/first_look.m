%% first unstable equilibrium analysis
x_0 = [ 3.92281003  2.01809685 -1.32301657];    % vx, vy, yaw rate
u_0 = [ 15. 150.];                              % df, omega rear
A = [%  vx              vy              yaw rate       
        -1.5109985      -0.94706725     2.082647;       % ax
        1.29276147      -0.78213853     -4.06254157;    % ay
        12.34951422     -14.01314503    -3.26871844;    % yaw accel
    ];
B = [%  df          omega rear
        0.02190618  0.03502706; % ax
        0.0796561   0.01008166; % ay
        1.3104512  -0.16326322; % yaw accel
    ];

C = eye(3);
D = zeros(3, 2);

sys = ss(A, B, C, D);
sys.StateName = {'vx', 'vy', 'yaw rate'};
sys.InputName = {'df', 'omega rear'};

G = zpk(sys);

%% First navrh LQR
vx_max = 0.5;
vy_max = 0.5;
yaw_rate_max = 0.3;

df_deg_max = 4;
omega_r_max = 12;

% 1. Váhové matice (Brysonovo pravidlo)
Q = diag([1/vx_max^2, 1/vy_max^2, 1/yaw_rate_max^2]);   % [vx, vy, yaw_rate]
R = diag([1/df_deg_max^2,   1/omega_r_max^2]);             % [df_deg, omega_r]

% 2. Výpočet spojitého MIMO LQR (nebo diskrétního přes lqrd pro Ts = 0.01 s)
[K, S, cl_poles] = lqr(A, B, Q, R);
% Pro 100 Hz diskrétní regulátor odkomentuj:
% Ts = 0.01;
% Kd = lqrd(A, B, Q, R, Ts);

disp('Matice zesílení K (2x3):');
disp(K);

disp('Póly uzavřené smyčky A - B*K [rad/s]:');
disp(cl_poles);

% 3. Kontrola fyzikálního chování na poruchu (auto se více přetáčí: dvy = +0.2, dr = -0.2)
dx_test = [0; 0.2; -0.2];
du_test = -K * dx_test;
u_total = u_0(:) + du_test;

fprintf('Zásah du: d_df = %+.2f deg, d_omega_r = %+.2f rad/s\n', du_test(1), du_test(2));
fprintf('Celkový vstup u: df = %.2f deg, omega_r = %.2f rad/s\n', u_total(1), u_total(2));