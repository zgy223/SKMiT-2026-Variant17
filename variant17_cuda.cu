#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
#include <chrono>
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <exception>
#include <utility>
#include <iomanip>
// Проверка принадлежности точки области D
static bool inside_D(double x, double y)
{
    double distance_big_squared = x * x + y * y;

    double shifted_y = std::abs(y) - 2.0;
    double distance_small_squared = x * x + shifted_y * shifted_y;

    bool inside_big_circle = distance_big_squared < 4.0;
    bool outside_small_circles = distance_small_squared > 1.0;

    return inside_big_circle && outside_small_circles;
}//判断是否在D内
// Граничное условие
double boundary_v0(double x, double y)
{
    return std::sin(x + y);
}//边界值

// Вычисление доли площади ячейки, принадлежащей области D计算网格单元属于区域D的面积比例
// Для полностью внутренних и внешних ячеек результат определяется без дополнительных вычислений. Для граничных ячеек используется выборка 16 x 16.
double area_fraction(double x,double y,double h1,double h2){
    //网格单元的绝对坐标范围
    const double ax = std::abs(x);
    const double ay = std::abs(y);

    const double xmin = std::max(0.0, ax-h1/2.0);
    const double xmax = ax+h1/2.0;
    const double ymin = std::max(0.0, ay-h2/2.0);
    const double ymax = ay+h2/2.0;

    //到大圆圆心距离平方的界限 
    const double big_min = xmin*xmin + ymin*ymin;
    const double big_max = xmax*xmax + ymax*ymax;

    //到最近小圆的平方距离的界
    const double dmin = std::max(0.0,
                            std::max(2.0-ymax, ymin-2.0));
    const double dmax = std::max(std::abs(ymin-2.0),
                                std::abs(ymax-2.0));

    const double small_min = xmin*xmin + dmin*dmin;
    const double small_max = xmax*xmax + dmax*dmax;

    //几何边界附近的保守容差
    const double guard = 1e-12;

    //Вся ячейка находится вне D整个单元格位于D之外
    if (big_min > 4.0+guard || small_max < 1.0-guard)
        return 0.0;

    //Вся ячейка находится внутри D整个单元格位于 D 内部
    if (big_max < 4.0-guard && small_min > 1.0+guard)
        return 1.0;

    //Сохраните исходную дискретизацию для граничных ячеек对边界单元保留原始采样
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

//算等式左边（一个内部点）Вычисление значения разностного оператора в одном узле
//const std::vector<double>&直接读取已有数组，不复制整个数组，也不允许函数修改它
double apply_at(const std::vector<double>& w, const std::vector<double>& diagonal, int i, int j, int N, double h1, double h2){
    int k=i*(N+1)+j;

    double horizontal = (w[k-(N+1)]+w[k+(N+1)])/(h1*h1);
    double vertical = (w[k-1]+w[k+1])/(h2*h2);

    return diagonal[k]*w[k] - horizontal-vertical;
}

//检查分块方案是否满足子区域的尺寸比例限制
bool blocks_fit_grid(int M, int N, int x_blocks, int y_blocks)
{
    if (x_blocks >= M || y_blocks >= N) {
        return false;
    }

    const long long min_x_nodes = 1LL + M / x_blocks;
    const long long max_x_nodes = min_x_nodes + (M % x_blocks != 0);
    const long long min_y_nodes = 1LL + N / y_blocks;
    const long long max_y_nodes = min_y_nodes + (N % y_blocks != 0);

    return max_x_nodes <= 2 * min_y_nodes && max_y_nodes <= 2 * min_x_nodes;//Проверка допустимости разбиения расчётной сетки
}

//选择一种分块方案。选择合适的二维MPI进程网格
bool choose_process_grid(int M, int N, int num_procs, int dims[2])
{
    MPI_Dims_create(num_procs, 2, dims);//Выбор двумерной решётки MPI-процессов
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

    return 1 + block_id * base + std::min(block_id, extra);//Глобальный индекс первого внутреннего узла блока
}

//Проверка ошибок CUDA и завершение MPI-программы при ошибке
//检查CUDA错误，并在出错时终止MPI程序
static void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 10);
    }
}

static const int THREADS = 256;//Число нитей в блоке
static const int MAX_REDUCTION_BLOCKS = 256;//Максимальное число блоков редукции

//Редукция внутри варпа с помощью shuffle
//利用shuffle进行warp内部归约
__device__ double warp_sum(double x) {
    for (int d = 16; d > 0; d >>= 1) {
        int lo = __shfl_down(__double2loint(x), d);
        int hi = __shfl_down(__double2hiint(x), d);
        x += __hiloint2double(hi, lo);
    }
    return x;
}

__device__ int grid_index(int t, int nj, int stride) {
    return (t / nj + 1) * stride + t % nj + 1;
}

//在GPU上并行计算差分算子
__global__ void stencil_kernel(const double* field, const double* diag,
                              double* result, int ni, int nj, int stride,
                              double inv_h1sq, double inv_h2sq, int mode) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i, j;
    if (mode == 1) {
        if (ni <= 2 || nj <= 2 || t >= (ni-2)*(nj-2)) return;
        i=t/(nj-2)+2; j=t%(nj-2)+2;
    } else if (mode == 2 && ni > 1 && nj > 1) {
        if (t >= 2*nj+2*(ni-2)) return;
        if (t < 2*nj) { i = t < nj ? 1 : ni; j=t%nj+1; }
        else { int u=t-2*nj; i=u/2+2; j=(u%2==0?1:nj); }
    } else {
        if (t >= ni*nj) return;
        i=t/nj+1; j=t%nj+1;
    }
    int k = i * stride + j;
    result[k] = diag[k] * field[k]
              - (field[k-stride] + field[k+stride]) * inv_h1sq
              - (field[k-1] + field[k+1]) * inv_h2sq;
}

//将边界值打包到连续的缓冲区中
__global__ void pack_halo(const double* a, double* b, int ni, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) { 
        b[t] = a[s + t + 1]; 
        b[nj+t] = a[ni*s+t+1]; 
    }
    if (t < ni) { 
        b[2*nj+t] = a[(t+1)*s+1]; 
        b[2*nj+ni+t] = a[(t+1)*s+nj]; 
    }
}
//Запись полученных данных в фиктивные слои将接收到的数据写入幽灵层
__global__ void unpack_halo(double* a, const double* b, int ni, int nj, int s,
                           bool up, bool down, bool left, bool right) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) {
        if (up)   a[t+1] = b[t];
        if (down) a[(ni+1)*s+t+1] = b[nj+t];
    }
    if (t < ni) {
        if (left)  a[(t+1)*s] = b[2*nj+t];
        if (right) a[(t+1)*s+nj+1] = b[2*nj+ni+t];
    }
}
//初始化残差、预条件残差及搜索方向
__global__ void init_pcg(const double* g, const double* Aw, const double* diag,
                         double* r, double* z, double* p, int n, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int k = grid_index(t, nj, s);
    r[k] = g[k] - Aw[k];
    z[k] = r[k] / diag[k];
    p[k] = z[k];
}

//联合更新数值解w、残差r及预条件残差z
__global__ void update_wrz(double* w, double* r, double* z, const double* p,
                          const double* Ap, const double* diag, double alpha,
                          int n, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int k = grid_index(t, nj, s);
    w[k] += alpha * p[k];
    r[k] -= alpha * Ap[k];
    z[k] = r[k] / diag[k];
}
//Обновление направления поиска更新搜索方向
__global__ void update_p(double* p, const double* z, double beta,
                         int n, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int k = grid_index(t, nj, s);
    p[k] = z[k] + beta * p[k];
}

//Первый этап редукции: вычисление частичных сумм
//归约的第一阶段：计算部分和
__global__ void dot_partial(const double* a, const double* b, double* partial,
                            int n, int nj, int stride, int nwarps, bool pair) {
    double x = 0.0, y = 0.0;
    const int step = gridDim.x * blockDim.x;
    for (long long t = blockIdx.x * blockDim.x + threadIdx.x; t < n; t += step) {
        int k = grid_index(static_cast<int>(t), nj, stride);
        double v = b[k];
        x += a[k] * v;
        if (pair) y += v * v;
    }
    x = warp_sum(x);
    if (pair) y = warp_sum(y);
    if ((threadIdx.x & 31) == 0) {
        int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        partial[warp] = x;
        if (pair) partial[nwarps+warp] = y;
    }
}
//归约的第二阶段，不使用共享内存对部分结果进行求和
//Второй этап редукции: суммирование частичных результатов без использования разделяемой памяти
__global__ void dot_finish(const double* partial, double* result, int nwarps) {
    int lane = threadIdx.x;
    const double* a = partial + blockIdx.x*nwarps;
    double x = 0.0;
    for (int i = lane; i < nwarps; i += 32) 
        x += a[i];

    x = warp_sum(x);
    
    if (lane == 0) 
        result[blockIdx.x] = x;
}

//累计计算、通信及数据传输的耗时
struct SolveTimes {
    double stencil, pcg_init, dot, wrz, direction, pack, h2d, d2h, mpi_halo, mpi_reduce;
    SolveTimes(): stencil(0), pcg_init(0), dot(0), wrz(0), direction(0), pack(0),
                  h2d(0), d2h(0), mpi_halo(0), mpi_reduce(0) {}
};
//管理GPU内存、计算及MPI通信
//Управление памятью GPU, вычислениями и MPI-обменами
struct GpuSolver {
    int ni, nj, stride, n, blocks, reduction_blocks, nwarps, halo_count;
    int nbr[4], count[4], offset[4];
    MPI_Comm comm;
    double inv_h1sq, inv_h2sq, cell;
    size_t bytes;
    double *w, *g, *diag, *r, *z, *p, *Ap;
    double *d_send, *d_recv, *h_send, *h_recv, *partial, *scalar;
    cudaEvent_t ev_start, ev_end;
    SolveTimes times;

    GpuSolver(int ni_, int nj_, int s, const int neighbours[4], MPI_Comm c,
              double h1, double h2): ni(ni_), nj(nj_), stride(s), n(ni*nj),
        blocks((n-1)/THREADS+1), reduction_blocks(std::min(blocks, MAX_REDUCTION_BLOCKS)),
        nwarps(reduction_blocks*(THREADS/32)), halo_count(2*ni+2*nj), comm(c),
        inv_h1sq(1.0/(h1*h1)), inv_h2sq(1.0/(h2*h2)), cell(h1*h2),
        
        bytes(static_cast<size_t>(ni+2)*stride*sizeof(double)),
        
        w(nullptr), g(nullptr), diag(nullptr), r(nullptr), z(nullptr), p(nullptr), Ap(nullptr),
        d_send(nullptr), d_recv(nullptr), h_send(nullptr), h_recv(nullptr), partial(nullptr), scalar(nullptr) {
        for (int i=0;i<4;++i) 
            nbr[i]=neighbours[i];
        count[0]=count[1]=nj; count[2]=count[3]=ni;
        offset[0]=0; offset[1]=nj; offset[2]=2*nj; offset[3]=2*nj+ni;
        
        alloc(w, bytes); 
        alloc(g, bytes); 
        alloc(diag, bytes); 
        alloc(r, bytes);
        alloc(z, bytes); 
        alloc(p, bytes); 
        alloc(Ap, bytes);
        alloc(partial, 2*static_cast<size_t>(nwarps)*sizeof(double));
        alloc(scalar, 2*sizeof(double));
        cuda_check(cudaMemset(p, 0, bytes), "zero search direction including physical boundary");
        
        //用于边界数据交换的CPU页锁定内存
        if (has_neighbours()) {
            size_t hb = size_t(halo_count)*sizeof(double);
            alloc(d_send,hb); alloc(d_recv,hb);
            cuda_check(cudaMallocHost((void**)&h_send,hb), "allocate pinned send buffer");
            cuda_check(cudaMallocHost((void**)&h_recv,hb), "allocate pinned receive buffer");
            std::fill(h_recv,h_recv+halo_count,0.0);
        }
        cuda_check(cudaEventCreate(&ev_start), "event start");
        cuda_check(cudaEventCreate(&ev_end), "event end");
        cuda_check(cudaDeviceSynchronize(), "initialization synchronize");
    }
    static void alloc(double*& a, size_t b) { cuda_check(cudaMalloc((void**)&a,b), "device allocation"); }
    
    bool has_neighbours() const {
        return nbr[0]!=MPI_PROC_NULL || nbr[1]!=MPI_PROC_NULL || nbr[2]!=MPI_PROC_NULL || nbr[3]!=MPI_PROC_NULL;
    }

    void start_kernel() { cuda_check(cudaEventRecord(ev_start,0), "start kernel timer"); }//记录开始事件
    void record_end() {
        cuda_check(cudaGetLastError(), "kernel launch");
        cuda_check(cudaEventRecord(ev_end,0), "end kernel timer");//记录结束事件
    }

    void collect_kernel(double& sum) {
        cuda_check(cudaEventSynchronize(ev_end), "kernel synchronize");
        float ms=0; cuda_check(cudaEventElapsedTime(&ms,ev_start,ev_end), "kernel elapsed time");
        sum += ms*0.001;
    }
    void end_kernel(double& sum) { record_end(); collect_kernel(sum); }
    
    //在CPU和GPU之间传输数据并进行时间测量。
    void copy_to_device(double* d, const double* h, size_t b, double& timer) {
        double t=MPI_Wtime(); 
        cuda_check(cudaMemcpy(d,h,b,cudaMemcpyHostToDevice), "copy H2D"); 
        timer+=MPI_Wtime()-t;
    }
    void copy_to_host(double* h, const double* d, size_t b, double& timer) {
        double t=MPI_Wtime(); 
        cuda_check(cudaMemcpy(h,d,b,cudaMemcpyDeviceToHost), "copy D2H"); 
        timer+=MPI_Wtime()-t;
    }
    void upload(const double* hw, const double* hg, const double* hd, double& timer) {
        copy_to_device(w,hw,bytes,timer); copy_to_device(g,hg,bytes,timer); copy_to_device(diag,hd,bytes,timer);
    }
    void launch_stencil(double* a, int mode) {
        int points=n;
        if (mode==1) points=std::max(0,ni-2)*std::max(0,nj-2);
        if (mode==2 && ni>1 && nj>1) points=2*nj+2*(ni-2);
        if (points>0) stencil_kernel<<<(points-1)/THREADS+1,THREADS>>>(a,diag,Ap,ni,nj,stride,inv_h1sq,inv_h2sq,mode);
    }
    
    //执行差分算子计算及边界交换
    void apply(double* a, bool compute=true) {
        if (!has_neighbours()) {
            if (compute) { 
                start_kernel(); 
                launch_stencil(a,0); 
                end_kernel(times.stencil); }
            return;
        }
        const int hb=(std::max(ni,nj)-1)/THREADS+1;
        const size_t hbytes=size_t(halo_count)*sizeof(double);
        start_kernel(); 
        pack_halo<<<hb,THREADS>>>(a,d_send,ni,nj,stride); 
        end_kernel(times.pack);
        copy_to_host(h_send,d_send,hbytes,times.d2h);
        MPI_Request req[8];
        
        double t=MPI_Wtime();
        for (int k=0;k<4;++k) MPI_Irecv(h_recv+offset[k],count[k],MPI_DOUBLE,nbr[k],k^1,comm,&req[k]);
        for (int k=0;k<4;++k) MPI_Isend(h_send+offset[k],count[k],MPI_DOUBLE,nbr[k],k,comm,&req[4+k]);
        times.mpi_halo += MPI_Wtime()-t;
        //在MPI交换边界值的同时，GPU对严格位于内部的点进行计算
        if (compute) { 
            start_kernel(); 
            launch_stencil(a,1); 
            record_end(); }
        t=MPI_Wtime(); 
        
        MPI_Waitall(8,req,MPI_STATUSES_IGNORE); times.mpi_halo+=MPI_Wtime()-t;
        
        if (compute) collect_kernel(times.stencil);
        
        copy_to_device(d_recv,h_recv,hbytes,times.h2d);
        start_kernel();
        unpack_halo<<<hb,THREADS>>>(a,d_recv,ni,nj,stride,nbr[0]!=MPI_PROC_NULL,nbr[1]!=MPI_PROC_NULL,nbr[2]!=MPI_PROC_NULL,nbr[3]!=MPI_PROC_NULL);
        end_kernel(times.pack);
        if (compute) { start_kernel(); launch_stencil(a,2); end_kernel(times.stencil); }
    }
    //调用PCG初始化核函数
    void init() {
        start_kernel(); 
        init_pcg<<<blocks,THREADS>>>(g,Ap,diag,r,z,p,n,nj,stride); 
        end_kernel(times.pcg_init);
    }
    //Локальная редукция на GPU и глобальная редукция MPIGPU归约和MPI全局归约
    void dots(const double* a, const double* b, bool pair, double out[2]) {
        start_kernel();
        dot_partial<<<reduction_blocks,THREADS>>>(a,b,partial,n,nj,stride,nwarps,pair);
        dot_finish<<<pair?2:1,32>>>(partial,scalar,nwarps);
        end_kernel(times.dot);
        double local[2]={0,0};
        copy_to_host(local,scalar,(pair?2:1)*sizeof(double),times.d2h);
        local[0]*=cell; 
        local[1]*=cell;
        double t=MPI_Wtime();
        MPI_Allreduce(local,out,pair?2:1,MPI_DOUBLE,MPI_SUM,comm);
        times.mpi_reduce+=MPI_Wtime()-t;
    }
    //调用w r z联合更新核函数
    void step(double alpha) {
        start_kernel(); update_wrz<<<blocks,THREADS>>>(w,r,z,p,Ap,diag,alpha,n,nj,stride); end_kernel(times.wrz);
    }
    //调用搜索方向更新核函数
    void direction(double beta) {
        start_kernel(); update_p<<<blocks,THREADS>>>(p,z,beta,n,nj,stride); end_kernel(times.direction);
    }
    //释放GPU显存、CPU页锁定内存及CUDA事件
    void release() {
        cuda_check(cudaEventDestroy(ev_start),"destroy start event"); cuda_check(cudaEventDestroy(ev_end),"destroy end event");
        double* arrays[]={w,g,diag,r,z,p,Ap,partial,scalar,d_send,d_recv};
        for (unsigned i=0;i<sizeof(arrays)/sizeof(arrays[0]);++i)
            if (arrays[i]) cuda_check(cudaFree(arrays[i]),"free device memory");
        if (h_send) cuda_check(cudaFreeHost(h_send),"free host send buffer");
        if (h_recv) cuda_check(cudaFreeHost(h_recv),"free host receive buffer");
    }
};

int main(int argc, char* argv[])
{
    MPI_Init(&argc,&argv);
    const double program_start = MPI_Wtime();
    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    //MPI初始化，然后确定当前进程在所在计算节点上的局部编号
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    //然后获取GPU数量并选择GPU
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "get device count");
    if (device_count < 1) MPI_Abort(MPI_COMM_WORLD, 11);
    int selected_device = local_rank % device_count;
    cuda_check(cudaSetDevice(selected_device), "set device");
    //检查每个MPI进程是否使用独立的GPU
    char pci_id[32] = {0};
    cuda_check(cudaDeviceGetPCIBusId(pci_id,sizeof(pci_id),selected_device), "get GPU PCI ID");
    int local_size=0;
    MPI_Comm_size(local_comm,&local_size);
    std::vector<char> all_pci(static_cast<size_t>(local_size)*sizeof(pci_id),0);
    MPI_Allgather(pci_id,sizeof(pci_id),MPI_CHAR,all_pci.data(),sizeof(pci_id),MPI_CHAR,local_comm);
    
    for (int k=0;k<local_size;++k) {
        if (k!=local_rank && std::string(pci_id)==std::string(all_pci.data()+k*sizeof(pci_id))) {
            std::cerr << "Two ranks on the same node selected the same GPU. Request one GPU per rank.\n";
            MPI_Abort(MPI_COMM_WORLD,12);
        }
    }
    
    char node[MPI_MAX_PROCESSOR_NAME];
    int node_len=0;
    MPI_Get_processor_name(node,&node_len);
    std::cout << "Rank " << rank << " on " << std::string(node,node_len)
              << ": local rank " << local_rank << ", CUDA device " << selected_device
              << ", PCI " << pci_id << std::endl;
    MPI_Comm_free(&local_comm);


    int mpi_M = 80;
    int mpi_N = 80;
    //求解输出参数及迭代次数限制
    bool save_solution = true;
    int iteration_limit = 0;
    bool valid_args = (argc == 1 || argc >= 3);
    if (argc >= 3) {
        try {
            std::size_t m_end = 0, n_end = 0;
            mpi_M = std::stoi(argv[1], &m_end);
            mpi_N = std::stoi(argv[2], &n_end);
            valid_args = argv[1][m_end] == '\0' && argv[2][n_end] == '\0';
            for (int k = 3; k < argc && valid_args; ++k) {
                std::string arg = argv[k];
                if (arg == "--no-output") {
                    save_solution = false;
                } else if (arg == "--max-iter" && k + 1 < argc && iteration_limit == 0) {
                    std::size_t end = 0;
                    iteration_limit = std::stoi(argv[++k], &end);
                    valid_args = argv[k][end] == '\0' && iteration_limit > 0;
                    save_solution = false;
                } else {
                    valid_args = false;
                }
            }
        } catch (const std::exception&) {
            valid_args = false;
        }
    }

    

    //检查输入是否合法、数组下标是否超出int范围  
    if (!valid_args || mpi_M < 2 || mpi_N < 2 ||(mpi_M + 1LL) * (mpi_N + 1LL) > INT_MAX) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " [M N [--no-output] [--max-iter K]]\n" << "Required: M and N >= 2, (M+1)*(N+1) <= INT_MAX\n";
        }

        MPI_Finalize();
        return 1;
    }

    int dims[2] = {0, 0};
    //确定进程排列
    if (!choose_process_grid(mpi_M, mpi_N, num_procs, dims)) {
        if (rank == 0) {
            std::cerr << "No balanced rectangular process grid for "<< mpi_M << " x " << mpi_N << " with " << num_procs
                      << " MPI processes.\n";
        }
        
        MPI_Finalize();
        return 1;
    }

    //算当前进程的块坐标
    
    MPI_Comm cart_comm;
    int periods[2] = {0, 0};
    int coords[2];
    //创建二维笛卡尔虚拟拓扑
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

    //确定当前进程负责的网格范围
    int i_begin = block_begin(inner_i, dims[0], block_i);
    int i_end   = block_begin(inner_i, dims[0], block_i + 1);
    int j_begin = block_begin(inner_j, dims[1], block_j);
    int j_end   = block_begin(inner_j, dims[1], block_j + 1);

    const int local_ni = i_end - i_begin;  
    const int local_nj = j_end - j_begin;  

    const int local_rows = local_ni + 2;   
    const int local_stride = local_nj + 2; 

    std::vector<double> local_w(local_rows * local_stride, 0.0);

    //
    int prev_i, next_i;
    int prev_j, next_j;
    //查找相邻进程
    MPI_Cart_shift(cart_comm, 0, 1, &prev_i, &next_i);
    MPI_Cart_shift(cart_comm, 1, 1, &prev_j, &next_j);

    
    const double mpi_A1 = -2.5, mpi_B1 = 2.5;
    const double mpi_A2 = -2.5, mpi_B2 = 2.5;
    const double mpi_h1 = (mpi_B1 - mpi_A1) / mpi_M;
    const double mpi_h2 = (mpi_B2 - mpi_A2) / mpi_N;


    //设置计算矩形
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

    //计算epsilon=h^2，然后为本块的内部点构造离散方程
    const double mpi_h = std::max(mpi_h1, mpi_h2);
    const double mpi_epsilon = mpi_h * mpi_h;
    const double mpi_outside_Q = 1.0 / (mpi_epsilon * mpi_epsilon);
    const double laplace_diagonal = 2.0 / (mpi_h1 * mpi_h1) + 2.0 / (mpi_h2 * mpi_h2);

    std::vector<double> local_g(local_w.size(), 0.0);
    std::vector<double> local_diagonal(local_w.size(), 0.0);
    std::vector<double> local_r(local_w.size(), 0.0);

    // 用串行版的公式初始化本块内部点的g和对角系数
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

    const int neighbours[4]={prev_i,next_i,prev_j,next_j};
    size_t free_before = 0, total_before = 0;
    
    cuda_check(cudaMemGetInfo(&free_before, &total_before), "GPU memory before allocation");
    
    GpuSolver gpu(local_ni,local_nj,local_stride,neighbours,cart_comm,mpi_h1,mpi_h2);
    double init_h2d=0.0;
    //将初始近似值和系数传输至GPU
    gpu.upload(local_w.data(),local_g.data(),local_diagonal.data(),init_h2d);
    
    size_t free_after = 0, total_after = 0;
    cuda_check(cudaMemGetInfo(&free_after, &total_after), "GPU memory after allocation");
    
    const double MiB = 1048576.0;
    const double used = double(total_after - free_after);
    std::printf("Rank %d GPU memory: %.1f / %.1f MiB (%.2f%% used); allocation delta: %.1f MiB\n",
                rank, used/MiB, total_after/MiB, 100.0*used/total_after,
                (double(free_before) - double(free_after))/MiB);
    std::fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    const double mpi_solve_start = MPI_Wtime();
    const double init_time=mpi_solve_start-program_start;

    //在GPU上计算初始残差、预处理残差以及搜索方向。
    gpu.apply(gpu.w);
    gpu.init();
    
    double scalars[2]={0,0};
    gpu.dots(gpu.z,gpu.r,false,scalars);
    
    double mpi_numerator=scalars[0];


    const double mpi_delta = 1e-8;
    const int mpi_max_iterations = iteration_limit > 0
        ? std::min(inner_i * inner_j, iteration_limit) : inner_i * inner_j;
    bool mpi_converged = (mpi_numerator == 0.0);
    int mpi_iterations_done = 0;
    double mpi_final_step_norm = 0.0;
    const char* mpi_error = nullptr;

    //PCG 方法的主要迭代循环。
    for (int iteration=1; iteration<=mpi_max_iterations && !mpi_converged; ++iteration) {
        gpu.apply(gpu.p);
        //
        gpu.dots(gpu.Ap,gpu.p,true,scalars);
        const double denominator=scalars[0];
        const double p_squared=scalars[1];
        if (!std::isfinite(mpi_numerator) || mpi_numerator<=0.0 ||
            !std::isfinite(denominator) || denominator<=0.0 || p_squared<0.0) {
            mpi_error="invalid inner product"; 
            break;
        }
        const double alpha=mpi_numerator/denominator;
        const double step_norm=std::abs(alpha)*std::sqrt(p_squared);
        if (!std::isfinite(step_norm)) { 
            mpi_error="invalid step norm"; 
            break; 
        }
        //联合更新三个向量
        gpu.step(alpha);
        mpi_iterations_done=iteration;
        mpi_final_step_norm=step_norm;
        if (step_norm<mpi_delta) { 
            mpi_converged=true; 
            break; 
        }
        gpu.dots(gpu.z,gpu.r,false,scalars);
        const double new_numerator=scalars[0];
        if (new_numerator==0.0) { 
            mpi_converged=true; 
            break; 
        }
        if (!std::isfinite(new_numerator) || new_numerator<0.0) {
            mpi_error="invalid residual inner product"; 
            break;
        }
        //更新搜索方向
        gpu.direction(new_numerator/mpi_numerator);
        mpi_numerator=new_numerator;
    }

    //保存求解时间及分项计时结果
    const double solve_end=MPI_Wtime();
    const double mpi_local_solve_time=solve_end-mpi_solve_start;
    const SolveTimes st=gpu.times;

    double mpi_solve_time=0;
    MPI_Reduce(&mpi_local_solve_time,&mpi_solve_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    
    double global_residual_checks[2]={0.0,0.0};
    double final_d2h=0.0;
    if (mpi_error==nullptr) {
        //更新最终数值解的幽灵层
        gpu.apply(gpu.w,false);
        gpu.copy_to_host(local_w.data(),gpu.w,gpu.bytes,final_d2h);
        gpu.copy_to_host(local_r.data(),gpu.r,gpu.bytes,final_d2h);
        double local_residual_checks[2]={0.0,0.0};
        for (int li=1;li<=local_ni;++li) {
            for (int lj=1;lj<=local_nj;++lj) {
                int k=li*local_stride+lj;
                double true_r=local_g[k]-apply_at(local_w,local_diagonal,li,lj,local_nj+1,mpi_h1,mpi_h2);
                if (!std::isfinite(true_r) || !std::isfinite(local_r[k])) {
                    local_residual_checks[0]=local_residual_checks[1]=INFINITY;
                } else {
                    local_residual_checks[0]=std::max(local_residual_checks[0],std::abs(true_r));
                    local_residual_checks[1]=std::max(local_residual_checks[1],std::abs(true_r-local_r[k]));
                }
            }
        }
        MPI_Allreduce(local_residual_checks,global_residual_checks,2,MPI_DOUBLE,MPI_MAX,cart_comm);
        if (!std::isfinite(global_residual_checks[0])) { 
            mpi_error="non-finite final residual"; 
            mpi_converged=false; 
        }
    }
    const double verify_time=MPI_Wtime()-solve_end;
    const double final_h2d=gpu.times.h2d-st.h2d;
    final_d2h+=gpu.times.d2h-st.d2h;

    //由0号进程打印一次结果
    if (rank == 0) {
        if (mpi_error != nullptr) {
            std::cerr << "Error: " << mpi_error << '\n';
        } else {
            if (iteration_limit > 0) {
                std::cout << "Run mode: capped benchmark\n"
                          << "Requested iteration limit: " << iteration_limit << '\n'
                          << "Stop reason: "
                          << (mpi_converged ? "convergence" : "iteration limit") << '\n';
            }
            std::cout << "Solve time (s): " << mpi_solve_time << '\n';
            std::cout << "Converged: " << (mpi_converged ? "yes" : "no") << '\n'
                      << "Iterations: " << mpi_iterations_done << '\n'
                      << "Step norm: " << mpi_final_step_norm << '\n'
                      << "w(1,1): " << local_w[local_stride + 1] << '\n'
                      << "Max true residual: " << global_residual_checks[0] << '\n'
                      << "Max residual difference: " << global_residual_checks[1] << '\n';
        }
    }


    //每个进程保存自己负责的子区域
    int output_error = 0;
    int global_output_error = 0;

    const double output_start=MPI_Wtime();
    if (save_solution && mpi_converged && mpi_error == nullptr) {
        //文件名包含网格大小、进程数和进程坐标
        std::string filename =
            "part_cuda_" + std::to_string(mpi_M) + "x"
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


    const double output_time=MPI_Wtime()-output_start;
    const double cleanup_start=MPI_Wtime();
    gpu.release();
    MPI_Comm_free(&cart_comm);
    const double cleanup_time=MPI_Wtime()-cleanup_start;
    const double final_time=MPI_Wtime()-solve_end;
    const double total_time=MPI_Wtime()-program_start;
    //收集所有MPI进程中的最大时间值
    const double metrics[]={init_time,init_h2d,st.stencil,st.pcg_init,st.dot,st.wrz,st.direction,
        st.pack,st.h2d,st.d2h,st.mpi_halo,st.mpi_reduce,verify_time,output_time,
        cleanup_time,final_time,final_h2d,final_d2h,total_time};
    double maxima[sizeof(metrics)/sizeof(metrics[0])]={0};
    MPI_Reduce(metrics,maxima,sizeof(metrics)/sizeof(metrics[0]),MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if (rank==0) {
        const char* labels[]={"Initialization time","Initialization H2D time","GPU stencil time",
            "GPU PCG initialization time","GPU dot reduction time","GPU w/r/z update time",
            "GPU p update time","GPU halo pack/unpack time","GPU solve H2D time",
            "GPU solve D2H time","MPI halo exchange time","MPI dot Allreduce time",
            "Final verification time","Solution output time","GPU cleanup time",
            "Finalization time","Final H2D time","Final D2H time","Total time"};
        std::cout << "Timing: maximum across MPI ranks; GPU kernel events, host wall time for copies/MPI.\n"
                  << "Halo communication and interior kernel may overlap; times are not additive.\n"
                  << "Total excludes MPI_Init, final timing reduction and MPI_Finalize.\n";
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

    const bool benchmark_completed =
        iteration_limit > 0 && mpi_iterations_done == iteration_limit;
    return (mpi_converged || benchmark_completed) ? 0 : 2;

 
    
}