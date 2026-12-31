//go:build !(darwin || dragonfly || freebsd || linux || netbsd || openbsd)

package assets

import "context"

var processLock = make(chan struct{}, 1)

// acquireLock only excludes goroutines of this process: syscall has no flock
// here. Two processes may then download the same file twice, and one of them may
// fail, but only a verified file is ever renamed to its target.
func acquireLock(ctx context.Context, _ string) (unlock func(), err error) {
	select {
	case processLock <- struct{}{}:
		return func() { <-processLock }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}
