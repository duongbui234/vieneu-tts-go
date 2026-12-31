package kernels

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/duongbui234/vieneu-tts-go/internal/gguf"
)

// spinLimit is how often a waiting goroutine polls before it parks, which is 25
// to 50 µs. That bridges the gaps between the kernels of one frame. Waking a
// parked goroutine takes about as long, and workers that park between kernels
// make the next one slower than a single thread would be.
const spinLimit = 100_000

// Pool runs functions on a fixed set of worker goroutines. A nil *Pool runs
// everything on the calling goroutine. A Pool that is no longer needed must be
// closed, or its goroutines leak.
type Pool struct {
	threads int
	mu      sync.Mutex // held for the whole of a Run, and by Close
	closed  bool
	workers sync.WaitGroup

	// These are written by Run before it signals start and are read by the
	// workers until the last one signals done.
	fn      func(workerID, numWorkers int)
	start   event
	pending atomic.Int32 // workers that have not finished fn yet
	done    event

	// A closure passed to Run would be allocated for each call, so the kernels
	// describe their work in rows, which runRows shares out.
	runRows func(workerID, numWorkers int)
	rows    rowJob
	nextRow atomic.Int64
}

// rowJob computes the rows [0, n) by calls of run, which is not a closure.
type rowJob struct {
	run  func(j *rowJob, lo, hi int)
	n    int
	q8   *gguf.Q8Matrix
	f32  *gguf.F32Matrix
	x, y []float32
	m    int
}

// NewPool starts a pool of the given number of threads, the caller of Run being
// one of them. If threads is 0 or less, the pool uses half of GOMAXPROCS, as
// hyper-threads share their vector units, but at least 4 where there are as
// many, and at most 8, beyond which memory bandwidth is the limit.
func NewPool(threads int) *Pool {
	procs := runtime.GOMAXPROCS(0)
	if threads <= 0 {
		threads = min(max(procs/2, 4), procs, 8)
	}
	spin := spinLimit
	if threads > procs {
		spin = 0 // whoever polls keeps the one it waits for from running
	}
	p := &Pool{threads: threads}
	p.runRows = p.shareRows
	p.start.init(spin)
	p.done.init(spin)
	for id := 1; id < threads; id++ {
		p.workers.Go(func() { p.work(id) })
	}
	return p
}

// Threads returns the number of goroutines that take part in a Run.
func (p *Pool) Threads() int {
	if p == nil {
		return 1
	}
	return p.threads
}

// worthwhile reports whether a kernel with this many multiply-adds should use
// the pool.
func (p *Pool) worthwhile(work int) bool {
	return p != nil && p.threads > 1 && work >= minParallelWork
}

// Run calls fn once for each workerID in [0, numWorkers), concurrently, and
// returns when all calls have. The caller runs worker 0. Concurrent Runs take
// turns, so fn must not call Run, Close or a kernel with the same pool: that
// deadlocks. Run panics if fn is nil or the pool is closed.
func (p *Pool) Run(fn func(workerID, numWorkers int)) {
	if fn == nil {
		// To the workers a nil fn means Close, so they would never signal done.
		panic("kernels: Run of a nil function")
	}
	if p == nil {
		fn(0, 1)
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.runLocked(fn)
}

func (p *Pool) runLocked(fn func(workerID, numWorkers int)) {
	if p.closed {
		panic("kernels: Run on a closed Pool")
	}
	if p.threads == 1 {
		fn(0, 1)
		return
	}
	p.fn = fn
	p.pending.Store(int32(p.threads - 1))
	last := p.done.count.Load()
	p.start.signal()
	// Deferred, so that a panic in fn leaves the pool usable.
	defer func() {
		p.done.wait(last)
		p.fn = nil
	}()
	fn(0, p.threads)
}

// runRowJob is Run for the kernels. It does not allocate.
func (p *Pool) runRowJob(j rowJob) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.rows = j
	p.nextRow.Store(0)
	p.runLocked(p.runRows)
	p.rows = rowJob{} // do not keep the matrices alive
}

// shareRows hands out chunks on demand, because cores can differ in speed. The
// result does not depend on who computes a chunk.
func (p *Pool) shareRows(_, numWorkers int) {
	j := &p.rows
	chunk := (j.n/(4*numWorkers) + rowGroup) / rowGroup * rowGroup
	for {
		hi := int(p.nextRow.Add(int64(chunk)))
		lo := hi - chunk
		if lo >= j.n {
			return
		}
		j.run(j, lo, min(hi, j.n))
	}
}

func (p *Pool) work(id int) {
	var last uint32
	for {
		last = p.start.wait(last)
		if p.fn == nil {
			return
		}
		p.fn(id, p.threads)
		if p.pending.Add(-1) == 0 {
			p.done.signal()
		}
	}
}

// Close stops the workers after the Run in progress, if any, and waits for them
// to exit. Further calls do nothing. Calling it from inside fn deadlocks.
func (p *Pool) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return
	}
	p.closed = true
	p.start.signal() // fn is nil between Runs
	p.workers.Wait()
}

// event is a counter that goroutines can wait on. A waiter polls it for a while
// before it parks, and signal takes no lock if nobody is parked.
type event struct {
	count  atomic.Uint32
	parked atomic.Int32
	spin   int
	mu     sync.Mutex
	cond   sync.Cond
}

func (e *event) init(spin int) {
	e.spin = spin
	e.cond.L = &e.mu
}

func (e *event) signal() {
	e.count.Add(1)
	// A waiter raises parked before it checks count for the last time, so
	// either it sees the new count or parked is seen here.
	if e.parked.Load() != 0 {
		e.mu.Lock()
		e.cond.Broadcast()
		e.mu.Unlock()
	}
}

// wait returns the count once it differs from last.
func (e *event) wait(last uint32) uint32 {
	for range e.spin {
		if n := e.count.Load(); n != last {
			return n
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.parked.Add(1)
	defer e.parked.Add(-1)
	for {
		if n := e.count.Load(); n != last {
			return n
		}
		e.cond.Wait()
	}
}
