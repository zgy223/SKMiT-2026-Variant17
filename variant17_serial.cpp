#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
#include <chrono>

static bool inside_D(double x, double y)
{
    double distance_big_squared = x * x + y * y;

    double shifted_y = std::abs(y) - 2.0;
    double distance_small_squared = x * x + shifted_y * shifted_y;

    bool inside_big_circle = distance_big_squared < 4.0;
    bool outside_small_circles = distance_small_squared > 1.0;

    return inside_big_circle && outside_small_circles;
}//判断是否在D内

double boundary_v0(double x, double y)
{
    return std::sin(x + y);
}//边界值

//计算网格小矩形在区域内的面积比
double area_fraction(double x,double y,double h1,double h2){
    int samples=16;//把小矩形分成16×16=256块
    int inside_count=0;

    for (int a = 0; a < samples; ++a){
        for (int b = 0; b < samples; ++b){ 
            double sample_x = x-h1/2.0+(a+0.5)*h1/samples;//+0.5:取每小块的中心，避免取在分割线上
            double sample_y = y-h2/2.0+(b+0.5)*h2/samples;

            if(inside_D(sample_x,sample_y))
           {
                ++inside_count;
            }
        }
    }
    return static_cast<double>(inside_count)/(samples*samples);//把整数转成小数，保证除法能得到 0.5 等结果，而不是整数除法的截断结果

           
}

//算等式左边（一个内部点）
//const std::vector<double>&直接读取已有数组，不复制整个数组，也不允许函数修改它
double apply_at(const std::vector<double>& w, const std::vector<double>& diagonal, int i, int j, int N, double h1, double h2){
    int k=i*(N+1)+j;

    double horizontal = (w[k-(N+1)]+w[k+(N+1)])/(h1*h1);//左点加右点除以h方
    double vertical = (w[k-1]+w[k+1])/(h2*h2);//上点加下点除以h方

    return diagonal[k]*w[k] - horizontal-vertical;//得到等式左边
}

//等式左边（所有内部点）
void apply_operator(const std::vector<double>& w, const std::vector<double>& diagonal, std::vector<double>& result, int M, int N, double h1, double h2){//result没有 const，所以允许修改这个数组
    std::fill(result.begin(), result.end(), 0.0);//先把结果数组全部清零，再填写内部点的结果

    //#pragma omp parallel for schedule(static)//每个线程写不同的result[k]
    for (int i = 1; i < M; ++i)
    {
        for (int j = 1; j < N; ++j){
            int k=i*(N+1)+j;

            result[k] = apply_at(w, diagonal, i, j, N, h1, h2);
        }
    }
    
}

//网格函数内积
double dot_product(const std::vector<double>& a, const std::vector<double>& b, int M, int N, double h1, double h2){
    double sum=0.0;
    //#pragma omp parallel for schedule(static) reduction(+:sum)//reduction(+:sum)的意思是各线程先分别累加自己的部分，结束后再把部分和相加，写回sum
    for (int i=1; i<M; ++i){
        for(int j=1;j<N; ++j){
            int k = i*(N+1)+j;

            sum += h1*h2*a[k]*b[k];
        }
    }
    return sum;
}


int main(int argc, char* argv[])
{
    //int threads = 1;

    /*if (argc >= 2){
        threads = std::stoi(argv[1]);
    }

    if (threads < 1){
        std::cout << "Thread count must be positive." << '\n';
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    #pragma omp parallel
    {
        #pragma omp single
        {
            std::cout << "Actual OpenMP threads: " << omp_get_num_threads() << '\n';
        }
    }//启动一个并行区域，由其中一个线程打印该区域实际参与的线程数

    std::cout << "Requested threads: " << threads << '\n';*/
    
    double A1=-2.5;
    double B1=2.5;//矩形的左右端点
    double A2=-2.5;
    double B2=2.5;//矩形的上下端点

    // 两个方向划分区间数
    //int M = 80;
    //int N = 80;
    if (argc != 4){
        std::cout << "Usage: " << argv[0] << " M N threads" << '\n';
        return 1;
    }

    int M = std::stoi(argv[1]);
    int N = std::stoi(argv[2]);
    int threads = std::stoi(argv[3]);

    if (M < 2 || N < 2 || threads < 1){
        std::cout << "Invalid grid size or thread count." << '\n';
        return 1;
    }

    /*omp_set_dynamic(0);
    omp_set_num_threads(threads);

    //#pragma omp parallel
    {
        //#pragma omp single
        {
            std::cout << "Actual OpenMP threads: " << omp_get_num_threads() << '\n';
        }
    }
*/
    std::cout << "Grid: " << M << " x " << N << '\n';
    //std::cout << "Requested threads: " << threads << '\n';
    //程序的运行方式变成./variant17_omp 400 600 2,三个参数依次表示 横向区间数、纵向区间数、线程数
    if (threads != 1){
        std::cout << "Serial program requires the last argument to be 1." << '\n';
        return 1;
    }

    std::cout << "Program: serial" << '\n';

    // 相邻网格点之间的距离(步长)
    double h1 = (B1 - A1) / M;
    double h2 = (B2 - A2) / N;

    double h = std::max(h1,h2);
    double epsilon = h*h;//是虚拟区域法的参数，不是之后控制迭代停止的精度参数
    double outside_Q = 1.0/(epsilon*epsilon);
    /*std::cout << "h = " << h << '\n';
    std::cout << "epsilon = " << epsilon << '\n';
    std::cout << "Outside Q = " << outside_Q << '\n';*/


    int inside_count = 0;//一共多少内部点

    int total_points = (M + 1) * (N + 1);//矩形共多少点

    std::vector<double> w(total_points, 0.0);//数组，要求的数值解
    std::vector<double> Q(total_points, 0.0);//保存系数
    std::vector<double> g(total_points, 0.0);//右端项g_ij=θ_ij+Qij*sin(xi+yj)
    std::vector<double> diagonal(total_points, 0.0);//中心点前面的系数d_ij = 2/h1^2 +2/h2^2 +Qij
    //d_ij*w_ij - (w_i-1,j +w_i+1,j)/h1^2 - (w_i,j-1 +w_i,j+1)/h2^2 = g_ij


    //网格点的坐标
    for (int i = 0; i <= M; ++i){
        double x = A1 + i * h1;

        for (int j = 0; j <= N; ++j){
            double y = A2 + j * h2;

            int k=i*(N+1)+j;

            if(i==0||i==M||j==0||j==N)//在边界
            {
                w[k]=boundary_v0(x,y);
            }

            if (inside_D(x,y)){//在内部
                ++inside_count;
            }
        }

    
    }
 
    //内部网格点的循环
    for (int i = 1; i < M; ++i){
        double x = A1 + i * h1;

        for (int j = 1; j < N; ++j){
            double y = A2 + j * h2;//只计算矩形内部点

            int k=i*(N+1)+j;//给内部点编号

            double fraction = area_fraction(x,y,h1,h2);
            Q[k] = (1.0-fraction)*outside_Q;//每个内部点对应的系数Q（根据该店所在小矩形所占的内部面积比不同而不同）
            g[k] = fraction+Q[k]*boundary_v0(x, y);
            diagonal[k] = 2.0/(h1*h1) + 2.0/(h2*h2) + Q[k];


        }

    
    }

    //int center_index = 10*(N+1)+10;//网格点编号

    auto solve_start = std::chrono::steady_clock::now();//计时1
    std::vector<double> Aw(total_points, 0.0);
    std::vector<double> r(total_points, 0.0);
// 对当前的解 w 做差分计算
    apply_operator(w, diagonal, Aw, M, N, h1, h2);

// 计算矩形内部点的初始残差
    //#pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i){
        for (int j = 1; j < N; ++j){
            int k = i * (N + 1) + j;

            r[k] = g[k] - Aw[k];
        }
    }

    std::vector<double> z(total_points, 0.0);//经过对角预条件处理的残差
    std::vector<double> p(total_points, 0.0);//本次修正解时使用的搜索方向
// 
    for (int i = 1; i < M; ++i){
        for (int j = 1; j < N; ++j){
            int k = i * (N + 1) + j;

            z[k] = r[k] / diagonal[k];
            p[k] = z[k];//第一次迭代的方向取p=z
        }
    }

    //计算第一次迭代的步长
    std::vector<double> Ap(total_points, 0.0);
    //apply_operator(p, diagonal, Ap, M, N, h1, h2);//计算方向p对应的Ap

    double numerator =dot_product(z, r, M, N, h1, h2);//计算公式中的内积
    //double denominator =dot_product(Ap, p, M, N, h1, h2);
    double delta = 1e-8;//控制迭代何时停止

    int max_iterations = (M-1)*(N-1);//迭代次数不超过内部未知量的个数
    bool converged = false;//
    
    int iterations_done = 0;
    double final_step_norm = 0.0;
    for (int iteration=1; iteration<=max_iterations; ++iteration){
        apply_operator(p, diagonal, Ap, M, N, h1, h2);//计算方向p对应的Ap
        double denominator =dot_product(Ap, p, M, N, h1, h2);

        if (!std::isfinite(numerator)|| numerator<=0.0||!std::isfinite(denominator)|| denominator <= 0.0)//std::isfinite() 检查数值是否有限
        {
            std::cout << "Error: invalid inner product." << '\n';
            return 1;
        }
        double alpha = numerator/denominator;
  // 在改变方向p之前，计算本次改变量的范数   
        double step_norm = std::abs(alpha) * std::sqrt(dot_product(p, p, M, N, h1, h2));//pp的内积开方乘以阿尔法

        if (!std::isfinite(step_norm))
        {
            std::cout << "Error: invalid step norm." << '\n';
            return 1;
        }

  //更新解和残差   
        //#pragma omp parallel for schedule(static)
        for(int i=1; i<M; ++i){
            for(int j=1; j<N; ++j){
                int k=i*(N+1)+j;

                w[k] = w[k] + alpha*p[k];
                r[k] -= alpha * Ap[k];
            }
        }
        iterations_done = iteration;
        final_step_norm = step_norm;

        //std::cout << "Iteration " << iteration << ", step norm: " << step_norm << '\n';
    //满足停止条件就退出循环    
        if (step_norm<delta){
            converged=true;
            break;
        }
    //重新计算预条件残差z
        //#pragma omp parallel for schedule(static)
        for(int i=1; i<M; ++i){
            for(int j=1; j<N; ++j){
                int k=i*(N+1)+j;

                z[k] = r[k] / diagonal[k];
            }
        }
        double new_numerator =dot_product(z, r, M, N, h1, h2);
    //残差恰好为零时已经满足离散方程    
        if (new_numerator==0.0){
            converged=true;
            break;
        }
        
        if (!std::isfinite(new_numerator) || new_numerator < 0.0)
        {
            std::cout << "Error: invalid residual inner product."<< '\n';
            return 1;
        }
     //准备下一轮搜索方向
        double beta = new_numerator / numerator;

        //#pragma omp parallel for schedule(static)
        for(int i=1; i<M; ++i){
            for(int j=1; j<N; ++j){
                int k=i*(N+1)+j;

                p[k] = z[k] + beta*p[k];
            }
        }
// 保存新值，供下一次迭代使用
        numerator = new_numerator;
 
    }

    double solve_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - solve_start).count();//计时2
    std::cout << "Solve time (s): " << solve_time << '\n';

    std::cout << "Converged: " << (converged ? "yes" : "no") << '\n';
    std::cout << "Iterations: " << iterations_done << '\n';
    std::cout << "Step norm: " << final_step_norm << '\n';
    /*if (denominator<=0.0)
    {
        std::cout << "Error: non-positive denominator." << '\n';
        return 1;
    }*/
    //std::cout << "Numerator:" << numerator << '\n';
    //std::cout << "Denominator:" << denominator << '\n';
    //std::cout << "first alpha:" << alpha << '\n';
    
    //std::cout << "Step norm: " << step_norm << '\n';
    //std::cout << "Stop tolerance: " << delta << '\n';

    //std::cout << "New numerator: " << new_numerator << '\n';
    //std::cout << "First beta: " << beta << '\n';

    apply_operator(w, diagonal, Aw, M, N, h1, h2);
    double max_true_residual = 0.0;
    double max_difference = 0.0;
    
    for(int i=1; i<M; ++i){
        for(int j=1; j<N; ++j){
            int k = i * (N + 1) + j;

            double true_residual = g[k] - Aw[k];
            max_true_residual = std::max(max_true_residual, std::abs(true_residual));//比较两种算法得到的残差
            max_difference = std::max(max_difference, std::abs(r[k] - true_residual));
           // max_difference = std::max(max_difference, difference); 
        }
    }
    std::cout << "max true residual: "<< max_true_residual << '\n';
    std::cout << "Residual check difference: "<< max_difference << '\n';

    //把结果写入CSV：
    //std::string filename = "my_solution_" + std::to_string(M)+ "x" + std::to_string(N) + "_t" + std::to_string(threads) + ".csv";
    std::string filename = "my_solution_" + std::to_string(M) + "x" + std::to_string(N) + "_serial.csv";
    std::ofstream output(filename);//打开文件用于写入
    if (!output){
        std::cout << "Error: cannot open output file." << '\n';
        return 1;
    }
    output.precision(17);//保留足够的有效数字，便于之后比较
    output << "i,j,x,y,w,inside_D\n";
    for (int i = 0; i <= M; ++i)
    {
        double x = A1 + i * h1;

       for (int j = 0; j <= N; ++j){
            double y = A2 + j * h2;
            int k = i * (N + 1) + j;
 
            output << i << ',' << j << ',' << x << ',' << y << ',' << w[k] << ',' << inside_D(x, y) << '\n';
        } //每一行保存一个点的编号、坐标、解值，以及是否在原区域内
    //最后一列用1表示是,0表示否
    }

    output.close();

    if (!output)
    {
        std::cout << "Error: failed to write solution." << '\n';
        return 1;
    }

    std::cout << "Solution saved: " << filename << '\n';
   
    


/*
 //std::cout << "Center after first update: "
          << w[10 * (N + 1) + 10] << '\n';

    std::cout << "Bottom-left after update: "
          << w[0] << '\n';
//    std::vector<double> test_w(total_points, 1.0);
    std::cout << "Inner product of ones: "
          << dot_product(test_w, test_w, M, N, h1, h2)
          << '\n';
    //std::cout << "z at (0, 0): "
          << z[10 * (N + 1) + 10] << '\n';
    std::cout << "z at (0, 1.5): "
          << z[10 * (N + 1) + 16] << '\n';
//测试残差
    std::cout << "Initial residual at (0, 0): "
          << r[10 * (N + 1) + 10] << '\n';
    std::cout << "Initial residual at (0, 1.5): "
          << r[10 * (N + 1) + 16] << '\n';  
    //测试内部点
    std::vector<double> test_w(total_points, 1.0);
    std::cout << "Apply to ones at (0, 0): "
          << apply_at(test_w, diagonal, 10, 10, N, h1, h2)
          << '\n';
    std::cout << "Apply to ones at (0, 1.5): "
          << apply_at(test_w, diagonal, 10, 16, N, h1, h2)
          << '\n';
    //测试所有点
    std::vector<double> test_result(total_points, 0.0);
    apply_operator(test_w, diagonal, test_result, M, N, h1, h2);
    std::cout << "Whole-array result at (0, 0): "
          << test_result[10 * (N + 1) + 10] << '\n';
    std::cout << "Whole-array result at (0, 1.5): "
          << test_result[10 * (N + 1) + 16] << '\n';


    std::cout << "Diagonal at (0, 0): "
          << diagonal[10 * (N + 1) + 10] << '\n';
    std::cout << "Diagonal at (0, 1.5): "
          << diagonal[10 * (N + 1) + 16] << '\n';
    std::cout << "g at (0, 0): "
          << g[10 * (N + 1) + 10] << '\n';

    std::cout << "g at (0, 1.5): "
          << g[10 * (N + 1) + 16] << '\n';
    std::cout << "Q at (0, 0): "
          << Q[10 * (N + 1) + 10] << '\n';

     std::cout << "Q at (0, 1.5): "
          << Q[10 * (N + 1) + 16] << '\n';
    std::cout << "Fraction at (0, 0): "
          << area_fraction(0.0, 0.0, h1, h2) << '\n';

    std::cout << "Fraction at (0, 1.5): "
          << area_fraction(0.0, 1.5, h1, h2) << '\n';
    std::cout << "Bottom-left value: " << w[0] << '\n';
    std::cout << "Top-right value: "
          << w[M * (N + 1) + N] << '\n';
    std::cout << "Array size: " << w.size() << '\n';
    std::cout << "Center index: " << center_index << '\n';
    std::cout << "Initial center value: " << w[center_index] << '\n'; 
    std::cout << "Total grid points: "
              << (M + 1) * (N + 1) << '\n';

    std::cout << "Points inside D: "
              << inside_count << '\n';*/

/*
    std::cout << "h1 = " << h1 << '\n';
    std::cout << "h2 = " << h2 << '\n';
    std::cout << "i = " << i
              << ", x = " << x << '\n';
    std::cout << "j = " << j
                  << ", y = " << y << '\n';
    std::cout <<  std::boolalpha;//会让结果显示成 true / false

    std::cout << "(0, 0):" << inside_D(0.0, 0.0) << '\n';
    std::cout << "(0, 1.5):" << inside_D(0.0, 1.5) << '\n';
    std::cout << "(2, 0):" << inside_D(2.0, 0.0) << '\n';
    
    std::cout << "(2, 0):" 
              << boundary_v0(2.0, 0.0) << '\n';
    std::cout << "(0, -2):" 
              << boundary_v0(0.0, -2.0) << '\n';*/

    return converged ? 0 : 2;
}