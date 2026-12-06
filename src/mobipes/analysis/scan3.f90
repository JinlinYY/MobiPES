program scan3
  use pes_shell
  implicit none
  real :: x(3,10), e, total
  integer :: k, status
  call pes_init(3)
  do
    read(*,*,iostat=status) x(:,1:9)
    if(status /= 0) exit
    call getpot(reshape(x(:,1:9)/auang, [27]), total)
    x(:,1:9)=x(:,1:9)/auang
    x(1,10)=max(norm2(x(:,7)-x(:,8)),norm2(x(:,8)-x(:,9)),norm2(x(:,7)-x(:,9)))
    e=0
    if(x(1,10)<r3f) call pot3b(x,e)
    write(*,'(2ES26.16)') e*627.509474, total*627.509474
  end do
end program scan3
