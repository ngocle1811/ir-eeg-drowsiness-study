from common_runtime import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    r=read(OUT/'results.json')
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,gridspec_kw={'height_ratios':[2,2,1]})
    for arm,name,color in [('frozen','Giữ mô hình mốc','#146453'),('rolling','Học cửa sổ trượt','#b45429')]:
        rows=r[arm]['per_time'];t=np.array(sorted(map(int,rows)))
        for ax,field in zip(axes[:2],['tp','fp']):
            ax.plot(t,[rows[str(x)][field] for x in t],marker='o',markersize=4,label=name,color=color,lw=2)
    rows=r['frozen']['per_time']
    axes[2].bar(t,[rows[str(x)]['unknown'] for x in t],width=19,color='#899893')
    axes[0].set(ylabel='Phiên KSS cao có báo',ylim=(-.5,20.5),yticks=[0,5,10,15,20])
    axes[1].set(ylabel='Phiên KSS thấp có báo',ylim=(-.5,16.5),yticks=[0,4,8,12,16])
    axes[2].set(ylabel='Thiếu kết quả',xlabel='Thời điểm xuất kết quả (giây từ đầu PVT)',xticks=t[::2])
    axes[0].legend(frameon=False,loc='lower right')
    for ax in axes:
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Cửa sổ 120 giây, cập nhật mỗi 30 giây',fontsize=17,y=.98)
    fig.text(.5,.93,'Đối chiếu nhãn KSS đầu phiên: 20 phiên cao, 16 phiên thấp.\nKhông phải đáp án buồn ngủ thay đổi từng phút.',ha='center',va='top',fontsize=10)
    fig.subplots_adjust(top=.84,bottom=.08,left=.09,right=.98,hspace=.12)
    fig.savefig(OUT/'ket_qua_theo_thoi_gian.png',dpi=160)
    plt.close(fig)
    print('PLOT SAVED',flush=True)


if __name__=='__main__':main()
