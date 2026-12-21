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

// MPI+CUDA: all PCG vectors stay on the GPU. Only halo buffers and
// reduced scalars cross PCIe during the solve. No cuBLAS/cuSPARSE or
// shared-memory reductions; warp shuffle supports compute capability 3.5.
static void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 10);
    }
}

static const int THREADS = 256;
static const int MAX_REDUCTION_BLOCKS = 256;

// CUDA 10.2 / sm_35: shuffle the two 32-bit halves of a double.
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

// mode 0: all points; 1: strictly interior; 2: boundary strip.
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

// Pack first/last rows and first/last columns into contiguous buffers.
// Neighbours along i have the same nj; neighbours along j have the same ni.
__global__ void pack_halo(const double* a, double* b, int ni, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < nj) { b[t] = a[s + t + 1]; b[nj+t] = a[ni*s+t+1]; }
    if (t < ni) { b[2*nj+t] = a[(t+1)*s+1]; b[2*nj+ni+t] = a[(t+1)*s+nj]; }
}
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

__global__ void init_pcg(const double* g, const double* Aw, const double* diag,
                         double* r, double* z, double* p, int n, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int k = grid_index(t, nj, s);
    r[k] = g[k] - Aw[k];
    z[k] = r[k] / diag[k];
    p[k] = z[k];
}

// Fused update of w, r and the preconditioned residual z.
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
__global__ void update_p(double* p, const double* z, double beta,
                         int n, int nj, int s) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int k = grid_index(t, nj, s);
    p[k] = z[k] + beta * p[k];
}

// First reduction: each warp writes one partial sum to GLOBAL memory.
// If pair=true, simultaneously compute (a,b) and (b,b).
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
// Second reduction: a single warp per result, again with no shared memory.
__global__ void dot_finish(const double* partial, double* result, int nwarps) {
    int lane = threadIdx.x;
    const double* a = partial + blockIdx.x*nwarps;
    double x = 0.0;
    for (int i = lane; i < nwarps; i += 32) x += a[i];
    x = warp_sum(x);
    if (lane == 0) result[blockIdx.x] = x;
}

struct SolveTimes {
    double stencil, pcg_init, dot, wrz, direction, pack, h2d, d2h, mpi_halo, mpi_reduce;
    SolveTimes(): stencil(0), pcg_init(0), dot(0), wrz(0), direction(0), pack(0),
                  h2d(0), d2h(0), mpi_halo(0), mpi_reduce(0) {}
};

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
        for (int i=0;i<4;++i) nbr[i]=neighbours[i];
        count[0]=count[1]=nj; count[2]=count[3]=ni;
        offset[0]=0; offset[1]=nj; offset[2]=2*nj; offset[3]=2*nj+ni;
        alloc(w, bytes); alloc(g, bytes); alloc(diag, bytes); alloc(r, bytes);
        alloc(z, bytes); alloc(p, bytes); alloc(Ap, bytes);
        alloc(partial, 2*static_cast<size_t>(nwarps)*sizeof(double));
        alloc(scalar, 2*sizeof(double));
        cuda_check(cudaMemset(p, 0, bytes), "zero search direction including physical boundary");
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
    void start_kernel() { cuda_check(cudaEventRecord(ev_start,0), "start kernel timer"); }
    void record_end() {
        cuda_check(cudaGetLastError(), "kernel launch");
        cuda_check(cudaEventRecord(ev_end,0), "end kernel timer");
    }
    void collect_kernel(double& sum) {
        cuda_check(cudaEventSynchronize(ev_end), "kernel synchronize");
        float ms=0; cuda_check(cudaEventElapsedTime(&ms,ev_start,ev_end), "kernel elapsed time");
        sum += ms*0.001;
    }
    void end_kernel(double& sum) { record_end(); collect_kernel(sum); }
    void copy_to_device(double* d, const double* h, size_t b, double& timer) {
        double t=MPI_Wtime(); cuda_check(cudaMemcpy(d,h,b,cudaMemcpyHostToDevice), "copy H2D"); timer+=MPI_Wtime()-t;
    }
    void copy_to_host(double* h, const double* d, size_t b, double& timer) {
        double t=MPI_Wtime(); cuda_check(cudaMemcpy(h,d,b,cudaMemcpyDeviceToHost), "copy D2H"); timer+=MPI_Wtime()-t;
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
    void apply(double* a, bool compute=true) {
        if (!has_neighbours()) {
            if (compute) { start_kernel(); launch_stencil(a,0); end_kernel(times.stencil); }
            return;
        }
        const int hb=(std::max(ni,nj)-1)/THREADS+1;
        const size_t hbytes=size_t(halo_count)*sizeof(double);
        start_kernel(); pack_halo<<<hb,THREADS>>>(a,d_send,ni,nj,stride); end_kernel(times.pack);
        copy_to_host(h_send,d_send,hbytes,times.d2h);
        MPI_Request req[8];
        // Directions 0/1 and 2/3 are opposite: sender tags identify the send direction.
        double t=MPI_Wtime();
        for (int k=0;k<4;++k) MPI_Irecv(h_recv+offset[k],count[k],MPI_DOUBLE,nbr[k],k^1,comm,&req[k]);
        for (int k=0;k<4;++k) MPI_Isend(h_send+offset[k],count[k],MPI_DOUBLE,nbr[k],k,comm,&req[4+k]);
        times.mpi_halo += MPI_Wtime()-t;
        // While MPI exchanges boundary values, GPU evaluates strictly interior points.
        if (compute) { start_kernel(); launch_stencil(a,1); record_end(); }
        t=MPI_Wtime(); MPI_Waitall(8,req,MPI_STATUSES_IGNORE); times.mpi_halo+=MPI_Wtime()-t;
        if (compute) collect_kernel(times.stencil);
        copy_to_device(d_recv,h_recv,hbytes,times.h2d);
        start_kernel();
        unpack_halo<<<hb,THREADS>>>(a,d_recv,ni,nj,stride,nbr[0]!=MPI_PROC_NULL,nbr[1]!=MPI_PROC_NULL,nbr[2]!=MPI_PROC_NULL,nbr[3]!=MPI_PROC_NULL);
        end_kernel(times.pack);
        if (compute) { start_kernel(); launch_stencil(a,2); end_kernel(times.stencil); }
    }
    void init() {
        start_kernel(); init_pcg<<<blocks,THREADS>>>(g,Ap,diag,r,z,p,n,nj,stride); end_kernel(times.pcg_init);
    }
    void dots(const double* a, const double* b, bool pair, double out[2]) {
        start_kernel();
        dot_partial<<<reduction_blocks,THREADS>>>(a,b,partial,n,nj,stride,nwarps,pair);
        dot_finish<<<pair?2:1,32>>>(partial,scalar,nwarps);
        end_kernel(times.dot);
        double local[2]={0,0};
        copy_to_host(local,scalar,(pair?2:1)*sizeof(double),times.d2h);
        local[0]*=cell; local[1]*=cell;
        double t=MPI_Wtime();
        MPI_Allreduce(local,out,pair?2:1,MPI_DOUBLE,MPI_SUM,comm);
        times.mpi_reduce+=MPI_Wtime()-t;
    }
    void step(double alpha) {
        start_kernel(); update_wrz<<<blocks,THREADS>>>(w,r,z,p,Ap,diag,alpha,n,nj,stride); end_kernel(times.wrz);
    }
    void direction(double beta) {
        start_kernel(); update_p<<<blocks,THREADS>>>(p,z,beta,n,nj,stride); end_kernel(times.direction);
    }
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

    // Determine the rank on this node using MPI, not launcher-specific variables.
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "get device count");
    if (device_count < 1) MPI_Abort(MPI_COMM_WORLD, 11);
    int selected_device = local_rank % device_count;
    cuda_check(cudaSetDevice(selected_device), "set device");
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

    //MPI_Dims_create(num_procs, 2, dims);

    int mpi_M = 80;
    int mpi_N = 80;
    bool save_solution = true;
    if (argc == 4 && std::string(argv[3]) == "--no-output") save_solution = false;
    bool valid_args = (argc == 1 || argc == 3 || (argc == 4 && !save_solution));

    //读取命令行里的MN
    if (argc == 3 || (argc == 4 && !save_solution)) {
        try {
            std::size_t m_end = 0, n_end = 0;
            mpi_M = std::stoi(argv[1], &m_end);
            mpi_N = std::stoi(argv[2], &n_end);
            valid_args = argv[1][m_end] == '\0' && argv[2][n_end] == '\0';
        } catch (const std::exception&) {
            valid_args = false;
        }
    }

    /*if (mpi_M < mpi_N && dims[0] > dims[1]) {
        std::swap(dims[0], dims[1]);
    }*/

    //检查输入是否合法、数组下标是否超出int范围  
    if (!valid_args || mpi_M < 2 || mpi_N < 2 ||(mpi_M + 1LL) * (mpi_N + 1LL) > INT_MAX) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " [M N [--no-output]]\n" << "Required: M and N >= 2, (M+1)*(N+1) <= INT_MAX\n";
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

    //算当前进程的块坐标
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
    const int local_stride = local_nj + 2; 

    std::vector<double> local_w(local_rows * local_stride, 0.0);

    //利用虚拟拓扑寻找相邻进程
    int prev_i, next_i;
    int prev_j, next_j;

    MPI_Cart_shift(cart_comm, 0, 1, &prev_i, &next_i);
    MPI_Cart_shift(cart_comm, 1, 1, &prev_j, &next_j);

    //const int mpi_M = inner_i + 1;
    //const int mpi_N = inner_j + 1;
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

    // 用串行版的公式初始化本块内部点的 g 和对角系数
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
    GpuSolver gpu(local_ni,local_nj,local_stride,neighbours,cart_comm,mpi_h1,mpi_h2);
    double init_h2d=0.0;
    gpu.upload(local_w.data(),local_g.data(),local_diagonal.data(),init_h2d);
    MPI_Barrier(MPI_COMM_WORLD);
    const double mpi_solve_start = MPI_Wtime();
    const double init_time=mpi_solve_start-program_start;

    // Initial residual, diagonal preconditioner, and search direction on GPU.
    gpu.apply(gpu.w);
    gpu.init();
    double scalars[2]={0,0};
    gpu.dots(gpu.z,gpu.r,false,scalars);
    double mpi_numerator=scalars[0];

    const double mpi_delta = 1e-8;
    const int mpi_max_iterations = inner_i * inner_j;
    bool mpi_converged = (mpi_numerator == 0.0);
    int mpi_iterations_done = 0;
    double mpi_final_step_norm = 0.0;
    const char* mpi_error = nullptr;

    for (int iteration=1; iteration<=mpi_max_iterations && !mpi_converged; ++iteration) {
        gpu.apply(gpu.p);
        // Combine (Ap,p) and (p,p) into one GPU reduction and one MPI_Allreduce.
        gpu.dots(gpu.Ap,gpu.p,true,scalars);
        const double denominator=scalars[0];
        const double p_squared=scalars[1];
        if (!std::isfinite(mpi_numerator) || mpi_numerator<=0.0 ||
            !std::isfinite(denominator) || denominator<=0.0 || p_squared<0.0) {
            mpi_error="invalid inner product"; break;
        }
        const double alpha=mpi_numerator/denominator;
        const double step_norm=std::abs(alpha)*std::sqrt(p_squared);
        if (!std::isfinite(step_norm)) { mpi_error="invalid step norm"; break; }
        gpu.step(alpha);
        mpi_iterations_done=iteration;
        mpi_final_step_norm=step_norm;
        if (step_norm<mpi_delta) { mpi_converged=true; break; }
        gpu.dots(gpu.z,gpu.r,false,scalars);
        const double new_numerator=scalars[0];
        if (new_numerator==0.0) { mpi_converged=true; break; }
        if (!std::isfinite(new_numerator) || new_numerator<0.0) {
            mpi_error="invalid residual inner product"; break;
        }
        gpu.direction(new_numerator/mpi_numerator);
        mpi_numerator=new_numerator;
    }

    // Snapshot solve-only timings (before verification/solution output).
    const double solve_end=MPI_Wtime();
    const double mpi_local_solve_time=solve_end-mpi_solve_start;
    const SolveTimes st=gpu.times;
    double mpi_solve_time=0;
    MPI_Reduce(&mpi_local_solve_time,&mpi_solve_time,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    // Independent CPU evaluation of the final true residual. Refresh w halos
    // first, then download w and recursive residual r just once.
    double global_residual_checks[2]={0.0,0.0};
    double final_d2h=0.0;
    if (mpi_error==nullptr) {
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
        if (!std::isfinite(global_residual_checks[0])) { mpi_error="non-finite final residual"; mpi_converged=false; }
    }
    const double verify_time=MPI_Wtime()-solve_end;
    const double final_h2d=gpu.times.h2d-st.h2d;
    final_d2h+=gpu.times.d2h-st.d2h;

    //由0号进程打印一次结果
    if (rank == 0) {
        if (mpi_error != nullptr) {
            std::cerr << "Error: " << mpi_error << '\n';
        } else {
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

    return mpi_converged ? 0 : 2;

 
    
}