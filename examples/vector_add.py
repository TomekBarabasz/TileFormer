
import torch
import cuda.tile as ct


@ct.kernel
def vector_add(a,b,c, tile_size:ct.Constant[int]):
   pid = ct.bid(0)

   # load
   a_tile = ct.load(a, index=(pid,), shape=(tile_size,))
   b_tile = ct.load(b, index=(pid,), shape=(tile_size,))

   #perform operation
   result = a_tile + b_tile

   #store
   ct.store(c, index=(pid,), tile=result)

def test():
   vector_size = 2**12
   tile_size = 2**4
   grid = (ct.cdiv(vector_size, tile_size), 1, 1)
   a = torch.rand(vector_size, device="cuda", dtype=torch.float64)
   b = torch.rand(vector_size, device="cuda", dtype=torch.float64)
   c = torch.zeros_like(a)

   # launch kernel (tensory PyTorch idą do ct.launch bezpośrednio)
   ct.launch(torch.cuda.current_stream(),
             grid,
             vector_add,
             (a,b,c,tile_size))

   # verify results
   torch.testing.assert_close(c, a + b)
   print("✓ vector_add_example passed!")


if __name__ == "__main__":
    test()
