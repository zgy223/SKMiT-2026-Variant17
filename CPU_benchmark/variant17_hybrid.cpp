#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
#include <chrono>
#include <mpi.h>
#include <climits>
#include <exception>
#include <utility>
#include <omp.h>
#include <iomanip>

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
    // Bounds of absolute coordinates over the cell.
    const double ax = std::abs(x);
    const double ay = std::abs(y);

    const double xmin = std::max(0.0, ax-h1/2.0);
    const double xmax = ax+h1/2.0;
    const double ymin = std::max(0.0, ay-h2/2.0);
    const double ymax = ay+h2/2.0;

    // Bounds of squared distance to the large circle centre.
    const double big_min = xmin*xmin + ymin*ymin;
    const double big_max = xmax*xmax + ymax*ymax;

    // Bounds of squared distance to the nearest small circle.
    const double dmin = std::max(0.0,
                            std::max(2.0-ymax, ymin-2.0));
    const double dmax = std::max(std::abs(ymin-2.0),
                                std::abs(ymax-2.0));

    const double small_min = xmin*xmin + dmin*dmin;
    const double small_max = xmax*xmax + dmax*dmax;

    // Conservative tolerance near geometric boundaries.
    const double guard = 1e-12;

    // Entire cell is outside D.
    if (big_min > 4.0+guard || small_max < 1.0-guard)
        return 0.0;

    // Entire cell is inside D.
    if (big_max < 4.0-guard && small_min > 1.0+guard)
        return 1.0;

    // Keep the original sampling for boundary cells.
    int samples=16;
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

    double horizontal = (w[k-(N+1)]+w[k+(N+1)])/(h1*h1);
    double vertical = (w[k-1]+w[k+1])/(h2*h2);

    return diagonal[k]*w[k] - horizontal-vertical;
}

//等式左边（所有内部点）
void apply_operator(const std::vector<double>& w, const std::vector<double>& diagonal, std::vector<double>& result, int M, int N, double h1, double h2){
    std::fill(result.begin(), result.end(), 0.0);

    for (int i = 1; i < M; ++i)
    {
        for (int j = 1; j < N; ++j){
            int k=i*(N+1)+j;

            result[k] = apply_at(w, diagonal, i, j, N, h1, h2);
        }
    }
    
}

//网格函数内积,只算本进程的加权内积
double dot_product(const std::vector<double>& a, const std::vector<double>& b, int M, int N, double h1, double h2){
    double sum=0.0;

    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (int i=1; i<M; ++i){
        for(int j=1;j<N; ++j){
            int k = i*(N+1)+j;

            sum += h1*h2*a[k]*b[k];
        }
    }
    return sum;
}

//把所有进程的局部结果相加，每个进程都收到同一个全局内积
static double dot_time=0, reduce_time=0, stencil_time=0, halo_time=0;

double mpi_dot_product(const std::vector<double>& a, const std::vector<double>& b, int local_M, int local_N, double h1, double h2)
{
    double timer = MPI_Wtime();
    double local_sum = dot_product(a, b, local_M, local_N, h1, h2);
    dot_time += MPI_Wtime()-timer;
    double global_sum = 0.0;
    timer = MPI_Wtime();

    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    reduce_time += MPI_Wtime()-timer;
    return global_sum;
}


//检查一种分块方案。
bool blocks_fit_grid(int M, int N, int x_blocks, int y_blocks)
{
    if (x_blocks >= M || y_blocks >= N) {
        return false;
    }

    const long long min_x_nodes = 1LL + M / x_blocks;
    const long long max_x_nodes = min_x_nodes + (M % x_blocks != 0);
    const long long min_y_nodes = 1LL + N / y_blocks;
    const long long max_y_nodes = min_y_nodes + (N % y_blocks != 0);

    return max_x_nodes <= 2 * min_y_nodes && max_y_nodes <= 2 * min_x_nodes;
}

//选择一种分块方案。
bool choose_process_grid(int M, int N, int num_procs, int dims[2])
{
    MPI_Dims_create(num_procs, 2, dims);
    if (M < N && dims[0] > dims[1]) {
        std::swap(dims[0], dims[1]);
    }
    if (blocks_fit_grid(M, N, dims[0], dims[1])) {
        return true;
    }

    
    const int max_x_blocks = std::min(M - 1, num_procs);
    for (int x_blocks = 1; x_blocks <= max_x_blocks; ++x_blocks) {//MPI推荐的排列不合适时，再检查其余的进程数因子对。
        if (num_procs % x_blocks != 0) {
            continue;
        }
        const int y_blocks = num_procs / x_blocks;
        if (blocks_fit_grid(M, N, x_blocks, y_blocks)) {
            dims[0] = x_blocks;
            dims[1] = y_blocks;

            return true;
        }
    }
    return false;
}


//算某一块从哪个全局内部点开始。
int block_begin(int inner_points, int num_blocks, int block_id)
{
    int base = inner_points / num_blocks;
    int extra = inner_points % num_blocks;

    return 1 + block_id * base + std::min(block_id, extra);
}


//通信与计算重叠
void apply_operator_mpi(
    std::vector<double>& field,
    const std::vector<double>& diagonal,
    std::vector<double>& result,
    int local_ni, int local_nj, int local_stride,
    int prev_i, int next_i, int prev_j, int next_j,
    MPI_Datatype column_type, MPI_Comm cart_comm,
    double h1, double h2)
{
    const int first_row = local_stride;
    const int last_row = local_ni * local_stride;
    const int bottom_row = (local_ni + 1) * local_stride;
    const int right_col = local_nj + 1;

    MPI_Request requests[8];
    double timer = MPI_Wtime();

    //非阻塞接收
    MPI_Irecv(&field[1], local_nj, MPI_DOUBLE,
              prev_i, 0, cart_comm, &requests[0]);

    MPI_Irecv(&field[bottom_row + 1], local_nj, MPI_DOUBLE,
              next_i, 1, cart_comm, &requests[1]);

    MPI_Irecv(&field[first_row], 1, column_type,
              prev_j, 2, cart_comm, &requests[2]);

    MPI_Irecv(&field[first_row + right_col], 1, column_type,
              next_j, 3, cart_comm, &requests[3]);

    //非阻塞发送
    MPI_Isend(&field[last_row + 1], local_nj, MPI_DOUBLE,
              next_i, 0, cart_comm, &requests[4]);

    MPI_Isend(&field[first_row + 1], local_nj, MPI_DOUBLE,
              prev_i, 1, cart_comm, &requests[5]);

    MPI_Isend(&field[first_row + local_nj], 1, column_type,
              next_j, 2, cart_comm, &requests[6]);

    MPI_Isend(&field[first_row + 1], 1, column_type,
              prev_j, 3, cart_comm, &requests[7]);
    halo_time += MPI_Wtime()-timer;
    timer=MPI_Wtime();

    //通信期间计算不依赖邻居数据的内部点
    #pragma omp parallel for schedule(static)
    for (int i = 2; i < local_ni; ++i) {
        for (int j = 2; j < local_nj; ++j) {
            int k = i * local_stride + j;

            result[k] = apply_at(field, diagonal, i, j, local_nj + 1, h1, h2);
        }
    }

    //等待所有通信完成
    stencil_time += MPI_Wtime()-timer;
    timer=MPI_Wtime();
    MPI_Waitall(8, requests, MPI_STATUSES_IGNORE);
    halo_time += MPI_Wtime()-timer;
    timer=MPI_Wtime();

    //计算本块的边缘点
    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= local_ni; ++i) {
        if (i == 1 || i == local_ni) {
            for (int j = 1; j <= local_nj; ++j) {
                int k = i * local_stride + j;

                result[k] = apply_at(field, diagonal, i, j, local_nj + 1, h1, h2);
            }
        }
        else {
            int k = i * local_stride + 1;

            result[k] = apply_at(field, diagonal, i, 1, local_nj + 1, h1, h2);

            if (local_nj > 1) {
                k = i * local_stride + local_nj;

                result[k] = apply_at(field, diagonal, i, local_nj, local_nj + 1, h1, h2);
            }
        }
    }
    stencil_time += MPI_Wtime()-timer;
}


int main(int argc, char* argv[])
{
    int provided;

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    const double program_start = MPI_Wtime();

    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI thread support is insufficient." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    
    //MPI_Dims_create(num_procs, 2, dims);

    int mpi_M = 80;
    int mpi_N = 80;
    int iteration_limit = 0;
    bool save_solution = true;
    bool valid_args = (argc == 1 || argc >= 3);
    if (argc >= 3) {
        try {
            std::size_t me=0, ne=0;
            mpi_M=std::stoi(argv[1], &me);
            mpi_N=std::stoi(argv[2], &ne);
            valid_args=argv[1][me]=='\0' && argv[2][ne]=='\0';
            for (int k=3; k<argc && valid_args; ++k) {
                std::string arg=argv[k];
                if (arg=="--no-output") save_solution=false;
                else if (arg=="--max-iter" && k+1<argc && iteration_limit==0) {
                    std::size_t end=0;
                    iteration_limit=std::stoi(argv[++k], &end);
                    valid_args=argv[k][end]=='\0' && iteration_limit>0;
                    save_solution=false;
                } else valid_args=false;
            }
        } catch (const std::exception&) { valid_args=false; }
    }

    if (!valid_args || mpi_M < 2 || mpi_N < 2 ||(mpi_M + 1LL) * (mpi_N + 1LL) > INT_MAX) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " [M N [--no-output] [--max-iter K]]\n" << "Required: M and N >= 2, (M+1)*(N+1) <= INT_MAX\n";
        }

        MPI_Finalize();
        return 1;
    }

    int dims[2] = {0, 0};//确定进程排列
    if (!choose_process_grid(mpi_M, mpi_N, num_procs, dims)) {
        if (rank == 0) {
            std::cerr << "No balanced rectangular process grid for "<< mpi_M << " x " << mpi_N << " with " << num_procs
                      << " MPI processes.\n";
        }
        
        MPI_Finalize();
        return 1;
    }

    //创建二维笛卡尔虚拟拓扑
    MPI_Comm cart_comm;
    int periods[2] = {0, 0};
    int coords[2];

    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    const int block_i = coords[0];
    const int block_j = coords[1];


    const int inner_i = mpi_M - 1;
    const int inner_j = mpi_N - 1;

    if (rank == 0) {
        std::cout << "Grid: " << mpi_M << " x " << mpi_N << '\n';
        std::cout << "Process grid: " << dims[0] << " x " << dims[1] << '\n';
    }

    //const int inner_i = 80 - 1;  
    //const int inner_j = 80 - 1;  

    //算当前块负责的范围
    int i_begin = block_begin(inner_i, dims[0], block_i);
    int i_end   = block_begin(inner_i, dims[0], block_i + 1);
    int j_begin = block_begin(inner_j, dims[1], block_j);
    int j_end   = block_begin(inner_j, dims[1], block_j + 1);

    const int local_ni = i_end - i_begin;  
    const int local_nj = j_end - j_begin;  

    const int local_rows = local_ni + 2;   
    double boundary_time=0, coefficients_time=0;
    const int local_stride = local_nj + 2; 

    std::vector<double> local_w(local_rows * local_stride, 0.0);

    //利用虚拟拓扑寻找四个相邻进程
    int prev_i, next_i;
    int prev_j, next_j;

    MPI_Cart_shift(cart_comm, 0, 1, &prev_i, &next_i);
    MPI_Cart_shift(cart_comm, 1, 1, &prev_j, &next_j);


    MPI_Datatype column_type;
    MPI_Type_vector(local_ni, 1, local_stride, MPI_DOUBLE, &column_type);
    MPI_Type_commit(&column_type);

    //const int mpi_M = inner_i + 1;
    //const int mpi_N = inner_j + 1;
    const double mpi_A1 = -2.5, mpi_B1 = 2.5;
    const double mpi_A2 = -2.5, mpi_B2 = 2.5;
    const double mpi_h1 = (mpi_B1 - mpi_A1) / mpi_M;
    const double mpi_h2 = (mpi_B2 - mpi_A2) / mpi_N;


    //设置计算矩形
    const double t_boundary=MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int li = 0; li <= local_ni + 1; ++li) {
        const int i = i_begin + li - 1;
        const double x = mpi_A1 + i * mpi_h1;

        for (int lj = 0; lj <= local_nj + 1; ++lj) {
            const int j = j_begin + lj - 1;

            if (i == 0 || i == mpi_M || j == 0 || j == mpi_N) {
                const double y = mpi_A2 + j * mpi_h2;
                local_w[li * local_stride + lj] = boundary_v0(x, y);
            }
        }
    }
    boundary_time += MPI_Wtime()-t_boundary;

    //计算epsilon=h^2，然后为本块的内部点构造离散方程
    const double mpi_h = std::max(mpi_h1, mpi_h2);
    const double mpi_epsilon = mpi_h * mpi_h;
    const double mpi_outside_Q = 1.0 / (mpi_epsilon * mpi_epsilon);
    const double laplace_diagonal = 2.0 / (mpi_h1 * mpi_h1) + 2.0 / (mpi_h2 * mpi_h2);

    std::vector<double> local_g(local_w.size(), 0.0);
    std::vector<double> local_diagonal(local_w.size(), 0.0);
    std::vector<double> local_Aw(local_w.size(), 0.0);
    std::vector<double> local_r(local_w.size(), 0.0);

    // 初始化本块内部点的g和对角系数
    const double t_coefficients=MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int li = 1; li <= local_ni; ++li) {
        const int i = i_begin + li - 1;
        const double x = mpi_A1 + i * mpi_h1;

        for (int lj = 1; lj <= local_nj; ++lj) {
            const int j = j_begin + lj - 1;
            const double y = mpi_A2 + j * mpi_h2;
            const int k = li * local_stride + lj;

            const double fraction = area_fraction(x, y, mpi_h1, mpi_h2);
            const double q = (1.0 - fraction) * mpi_outside_Q;
            local_g[k] = fraction + q * boundary_v0(x, y);
            local_diagonal[k] = laplace_diagonal + q;
        }
    }
    coefficients_time += MPI_Wtime()-t_coefficients;

    std::vector<double> local_z(local_w.size(), 0.0);
    std::vector<double> local_p(local_w.size(), 0.0);
    std::vector<double> local_Ap(local_w.size(), 0.0);
    MPI_Barrier(MPI_COMM_WORLD);
    const double mpi_solve_start = MPI_Wtime();
    const double init_time=mpi_solve_start-program_start;
    double pcg_init=0, wrz=0, direction=0;//加开始时间
    
    
    const int local_M = local_ni + 1;
    const int local_N = local_nj + 1;

//计算初始Aw
    apply_operator_mpi(local_w, local_diagonal, local_Aw, local_ni, local_nj, local_stride,
                   prev_i, next_i, prev_j, next_j, column_type, cart_comm, mpi_h1, mpi_h2);
    
    const double t_r0=MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int li = 1; li <= local_ni; ++li) {
        for (int lj = 1; lj <= local_nj; ++lj) {
            const int k = li * local_stride + lj;
            local_r[k] = local_g[k] - local_Aw[k];
        }
    }
    pcg_init += MPI_Wtime()-t_r0;

    //初始化z,p并求全局内积(z,r)



    const double t_p0=MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int li = 1; li <= local_ni; ++li) {
        for (int lj = 1; lj <= local_nj; ++lj) {
            const int k = li * local_stride + lj;
            local_z[k] = local_r[k] / local_diagonal[k];
            local_p[k] = local_z[k];
        }
    }
    pcg_init += MPI_Wtime()-t_p0;

    //所有rank都调用，得到相同的全局内积
    double mpi_numerator = mpi_dot_product(local_z, local_r, local_M, local_N, mpi_h1, mpi_h2);



    const double mpi_delta = 1e-8;
    const int mpi_max_iterations = iteration_limit > 0 ? std::min(inner_i * inner_j, iteration_limit) : inner_i * inner_j;
    bool mpi_converged = (mpi_numerator == 0.0);
    int mpi_iterations_done = 0;
    double mpi_final_step_norm = 0.0;
    const char* mpi_error = nullptr;

    //求全局内积(Ap,p)
    for (int iteration = 1; iteration <= mpi_max_iterations && !mpi_converged; ++iteration) {
        apply_operator_mpi(local_p, local_diagonal, local_Ap, local_ni, local_nj, local_stride,
                   prev_i, next_i, prev_j, next_j, column_type, cart_comm, mpi_h1, mpi_h2);

        const double denominator = mpi_dot_product(local_Ap, local_p, local_M, local_N, mpi_h1, mpi_h2);
        if (!std::isfinite(mpi_numerator) || mpi_numerator <= 0.0 ||!std::isfinite(denominator) || denominator <= 0.0) {
            mpi_error = "invalid inner product";
            break;
        }
  
        //用alpha算这轮走多远,再算|alpha*p|
        const double alpha = mpi_numerator / denominator;
        const double p_squared = mpi_dot_product(local_p, local_p, local_M, local_N, mpi_h1, mpi_h2);
        const double step_norm = std::abs(alpha) * std::sqrt(p_squared);
        if (!std::isfinite(step_norm)) {
            mpi_error = "invalid step norm";
            break;
        }

        //更新解w和残差r
        const double t_wr=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (int li = 1; li <= local_ni; ++li) {
            for (int lj = 1; lj <= local_nj; ++lj) {
                const int k = li * local_stride + lj;
                local_w[k] += alpha * local_p[k];
                local_r[k] -= alpha * local_Ap[k];
            }
        }
        wrz += MPI_Wtime()-t_wr;

        mpi_iterations_done = iteration;
        mpi_final_step_norm = step_norm;
        if (step_norm < mpi_delta) {
            mpi_converged = true;
            break;
        }

        //用更新后的残差再算z和(z,r)
        const double t_z=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (int li = 1; li <= local_ni; ++li) {
            for (int lj = 1; lj <= local_nj; ++lj) {
                const int k = li * local_stride + lj;
                local_z[k] = local_r[k] / local_diagonal[k];
            }
        }
        wrz += MPI_Wtime()-t_z;

        const double new_numerator = mpi_dot_product(local_z, local_r, local_M, local_N, mpi_h1, mpi_h2);
        if (new_numerator == 0.0) {
            mpi_converged = true;
            break;
        }
        if (!std::isfinite(new_numerator) || new_numerator < 0.0) {
            mpi_error = "invalid residual inner product";
            break;
        }

        const double beta = new_numerator / mpi_numerator;

        const double t_p=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (int li = 1; li <= local_ni; ++li) {
            for (int lj = 1; lj <= local_nj; ++lj) {
                const int k = li * local_stride + lj;
                local_p[k] = local_z[k] + beta * local_p[k];
            }
        }
        direction += MPI_Wtime()-t_p;
        mpi_numerator = new_numerator;
    }

    //每个进程计算自己的耗时
    const double solve_end=MPI_Wtime();
    double mpi_local_solve_time=solve_end-mpi_solve_start;
    const double solve_metrics[]={stencil_time,pcg_init,dot_time,wrz,direction,halo_time,reduce_time};
    double mpi_solve_time = 0.0;
    MPI_Reduce(&mpi_local_solve_time, &mpi_solve_time, 1,MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);//加结束时间

    //用最终的w重新计算g-Aw
    double global_residual_checks[2] = {0.0, 0.0};

    if (mpi_error == nullptr) {
        apply_operator_mpi(local_w, local_diagonal, local_Aw, local_ni, local_nj, local_stride,
                   prev_i, next_i, prev_j, next_j, column_type, cart_comm, mpi_h1, mpi_h2);

        double local_residual_checks[2] = {0.0, 0.0};
        for (int li = 1; li <= local_ni; ++li) {
            for (int lj = 1; lj <= local_nj; ++lj) {
                const int k = li * local_stride + lj;
                const double true_r = local_g[k] - local_Aw[k];

                local_residual_checks[0] = std::max(local_residual_checks[0], std::abs(true_r));
                local_residual_checks[1] = std::max(local_residual_checks[1], std::abs(true_r - local_r[k]));
            }
        }

        MPI_Allreduce(local_residual_checks, global_residual_checks, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }

    //由0号进程打印一次结果
    if (rank == 0) {
        if (mpi_error != nullptr) {
            std::cerr << "Error: " << mpi_error << '\n';
        } else {
            if (iteration_limit > 0)
                std::cout << "Run mode: capped benchmark\nRequested iteration limit: " << iteration_limit
                          << "\nStop reason: " << (mpi_converged ? "convergence" : "iteration limit") << '\n';
            std::cout << "Solve time (s): " << mpi_solve_time << '\n';
            std::cout << "Converged: " << (mpi_converged ? "yes" : "no") << '\n'
                      << "Iterations: " << mpi_iterations_done << '\n'
                      << "Step norm: " << mpi_final_step_norm << '\n'
                      << "w(1,1): " << local_w[local_stride + 1] << '\n'
                      << "Max true residual: " << global_residual_checks[0] << '\n'
                      << "Max residual difference: " << global_residual_checks[1] << '\n';
        }
    }
/*    if (rank == 0) {
        if (mpi_error != nullptr) {
            std::cerr << "Error: " << mpi_error << '\n';
        } else {
            std::cout << ;
        }
    }*/

    //每个进程保存自己负责的子区域
    const double verify_time=MPI_Wtime()-solve_end;
    const double output_start=MPI_Wtime();
    int output_error = 0;
    int global_output_error = 0;

    if (save_solution && mpi_converged && mpi_error == nullptr) {
        //文件名包含网格大小、进程数和进程坐标
        std::string filename =
            "part_" + std::to_string(mpi_M) + "x"
            + std::to_string(mpi_N) + "_p"
            + std::to_string(num_procs) + "_"
            + std::to_string(block_i) + "_"
            + std::to_string(block_j) + ".txt";

        std::ofstream file(filename.c_str());

        file << "# i j w\n";
        file << std::setprecision(17);

        //确定输出范围，保留物理边界，不包含重复的幽灵点
        int output_i_begin = i_begin;
        int output_i_end = i_end;
        int output_j_begin = j_begin;
        int output_j_end = j_end;

        if (i_begin == 1)
            output_i_begin = 0;

        if (i_end == mpi_M)
            output_i_end = mpi_M + 1;

        if (j_begin == 1)
            output_j_begin = 0;

        if (j_end == mpi_N)
            output_j_end = mpi_N + 1;

        //输出全局网格编号及对应的数值解
        for (int i = output_i_begin; i < output_i_end; ++i) {
            for (int j = output_j_begin; j < output_j_end; ++j) {
                int li = i - i_begin + 1;
                int lj = j - j_begin + 1;

                int k = li * local_stride + lj;

                file << i << " " << j << " " << local_w[k] << "\n";
            }
        }

        file.close();

        if (!file) {
            output_error = 1;
            std::cerr << "Cannot write " << filename << "\n";
        }
    }

    MPI_Allreduce(&output_error, &global_output_error, 1, MPI_INT, MPI_MAX, cart_comm);

    //释放列数据类型并结束MPI
    const double output_time=MPI_Wtime()-output_start;
    MPI_Type_free(&column_type);
    MPI_Comm_free(&cart_comm);
    const double total_time=MPI_Wtime()-program_start;
    const double final_time=MPI_Wtime()-solve_end;
    const double metrics[]={init_time,boundary_time,coefficients_time,
        solve_metrics[0],solve_metrics[1],solve_metrics[2],solve_metrics[3],solve_metrics[4],
        solve_metrics[5],solve_metrics[6],verify_time,output_time,final_time,total_time};
    double maxima[sizeof(metrics)/sizeof(metrics[0])]={0};
    MPI_Reduce(metrics,maxima,sizeof(metrics)/sizeof(metrics[0]),MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if (rank==0) {
        const char* labels[]={"Initialization time","Boundary initialization time",
            "Coefficient initialization time","CPU stencil time","CPU PCG initialization time",
            "CPU dot time","CPU w/r/z update time","CPU p update time",
            "MPI halo post/wait time","MPI dot Allreduce time","Final verification time",
            "Solution output time","Finalization time","Total time"};
        std::cout << "Timing: maximum across MPI ranks; halo post/wait excludes overlapped computation.\n";
        for (unsigned i=0;i<sizeof(metrics)/sizeof(metrics[0]);++i)
            std::cout << labels[i] << " (s): " << maxima[i] << '\n';
    }
    MPI_Finalize();

    if (global_output_error != 0) {
        return 3;
    }
    if (mpi_error != nullptr) {
        return 1;
    }

    return (mpi_converged || (iteration_limit > 0 && mpi_iterations_done == iteration_limit)) ? 0 : 2;

    //const int first_owned = local_stride + 1;
/*    //做第一次迭代中对w和r的更新
    exchange_halos(local_p, local_ni, local_nj, local_stride, prev_i, next_i, prev_j, next_j, column_type);
    apply_operator(local_p, local_diagonal, local_Ap, local_M, local_N, mpi_h1, mpi_h2);

    const double mpi_denominator = mpi_dot_product(local_Ap, local_p,local_M, local_N,mpi_h1, mpi_h2);
    const double mpi_alpha = mpi_numerator / mpi_denominator;

    for (int li = 1; li <= local_ni; ++li) {
        for (int lj = 1; lj <= local_nj; ++lj) {
            const int k = li * local_stride + lj;

            local_w[k] += mpi_alpha * local_p[k];
            local_r[k] -= mpi_alpha * local_Ap[k];
        }
    }
    const int first_owned = local_stride + 1;
    
   // 每个 rank 打印自己的第一个内部点
    const int first_owned = local_stride + 1;
   //每个方向打印幽灵行或幽灵列的第一个值
    const int bottom_row = (local_ni + 1) * local_stride;
    const int right_col = local_nj + 1;

    MPI_Type_free(&column_type);

    std::vector<double> test_field(local_w.size(), -1.0);
    for (int li = 1; li <= local_ni; ++li) {
        for (int lj = 1; lj <= local_nj; ++lj) {
            const int global_i = i_begin + li - 1;
            const int global_j = j_begin + lj - 1;
            test_field[li * local_stride + lj] = 1000 * global_j + global_i;
        }
    }
    exchange_halos(test_field, local_ni, local_nj, local_stride, prev_i, next_i, prev_j, next_j, column_type);
    MPI_Type_free(&column_type);
    const int last_row = local_ni * local_stride;
    const int bottom_row = (local_ni + 1) * local_stride;
    const int right_col = local_nj + 1;

    MPI_Finalize();
    return 0;*/
    
    
}